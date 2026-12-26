//! cpal-based audio capture
//!
//! Uses the cpal crate for cross-platform audio input.
//! Works with PipeWire, PulseAudio, and ALSA backends.
//!
//! Note: cpal::Stream is not Send, so we run the audio capture in a
//! dedicated thread and communicate via channels.

use super::AudioCapture;
use crate::config::AudioConfig;
use crate::error::AudioError;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use tokio::sync::{mpsc, oneshot};

/// How long `start()` waits for the capture thread to confirm the stream is
/// running before returning anyway.
const STREAM_READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// Commands sent to the audio capture thread
enum CaptureCommand {
    Stop(oneshot::Sender<Vec<f32>>),
    /// Get current samples and clear the buffer (for continuous recording)
    GetSamples(oneshot::Sender<Vec<f32>>),
}

/// Preserve microphone samples across temporary queue backpressure. The
/// real-time callback never blocks on the async receiver. Pending audio is
/// retried with the next callback and flushed by the capture thread at stop.
#[derive(Default)]
struct CapturedAudio {
    recorded: Vec<f32>,
    pending: Vec<f32>,
}

impl CapturedAudio {
    fn record_chunk(&mut self, chunk: Vec<f32>, tx: &mpsc::Sender<Vec<f32>>) {
        self.recorded.extend_from_slice(&chunk);
        let chunk = if self.pending.is_empty() {
            chunk
        } else {
            self.pending.extend_from_slice(&chunk);
            std::mem::take(&mut self.pending)
        };
        match tx.try_send(chunk) {
            Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => {}
            Err(mpsc::error::TrySendError::Full(chunk)) => self.pending = chunk,
        }
    }

    fn finish(&mut self) -> (Vec<f32>, Vec<f32>) {
        (
            std::mem::take(&mut self.recorded),
            std::mem::take(&mut self.pending),
        )
    }
}

/// Parameters for building an audio input stream
struct StreamBuildParams {
    samples: Arc<Mutex<CapturedAudio>>,
    tx: mpsc::Sender<Vec<f32>>,
    source_channels: usize,
    /// Shared with the capture thread so the tail can be flushed on stop.
    /// The resampler lags its input by a chunk, so without this the last
    /// ~21ms of every recording stays stuck in the delay line (#641).
    resampler: Arc<Mutex<Option<super::resampler::StreamResampler>>>,
}

/// cpal-based audio capture implementation
pub struct CpalCapture {
    /// Audio configuration
    config: AudioConfig,
    /// Command sender to the capture thread
    cmd_tx: Option<std::sync::mpsc::Sender<CaptureCommand>>,
    /// Handle to the capture thread
    thread_handle: Option<thread::JoinHandle<()>>,
}

impl CpalCapture {
    /// Create a new cpal audio capture instance
    pub fn new(config: &AudioConfig) -> Result<Self, AudioError> {
        Ok(Self {
            config: config.clone(),
            cmd_tx: None,
            thread_handle: None,
        })
    }
}

/// Find an audio input device by name with flexible matching.
///
/// Matching strategy (in order):
/// 1. Exact match (case-sensitive)
/// 2. Exact match (case-insensitive)
/// 3. Substring match: device name contains the search term (case-insensitive)
///
/// This allows users to specify either:
/// - Full cpal device names: "alsa_input.pci-0000_00_1f.3.analog-stereo"
/// - PipeWire/PulseAudio short names: "vox_buffer"
/// - Partial device names: "analog-stereo"
///
/// Select the best matching audio device index from collected device names.
///
/// Matching priority:
/// 1. Exact match (case-sensitive)
/// 2. Exact match (case-insensitive)
/// 3. Substring match (case-insensitive)
fn select_device_index(
    names: &[Option<String>],
    device_name: &str,
) -> Option<(usize, &'static str)> {
    let search_lower = device_name.to_lowercase();

    if let Some(idx) = names.iter().position(|n| n.as_deref() == Some(device_name)) {
        return Some((idx, "exact"));
    }

    if let Some(idx) = names.iter().position(|n| {
        n.as_deref()
            .is_some_and(|s| s.to_lowercase() == search_lower)
    }) {
        return Some((idx, "case-insensitive"));
    }

    if let Some(idx) = names.iter().position(|n| {
        n.as_deref()
            .is_some_and(|s| s.to_lowercase().contains(&search_lower))
    }) {
        return Some((idx, "substring"));
    }

    None
}

fn find_audio_device(host: &cpal::Host, device_name: &str) -> Result<cpal::Device, AudioError> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let mut devices: Vec<(cpal::Device, Option<String>)> = host
        .input_devices()
        .map_err(|e| AudioError::Connection(e.to_string()))?
        .map(|d| {
            let name = d.name().ok();
            (d, name)
        })
        .collect();

    let names: Vec<Option<String>> = devices.iter().map(|(_, n)| n.clone()).collect();

    // Return the matched device directly from the first enumeration rather
    // than re-enumerating ALSA/PipeWire input_devices() (#1110).
    if let Some((idx, kind)) = select_device_index(&names, device_name) {
        let (device, matched_name) = devices.swap_remove(idx);
        tracing::debug!(
            "Found audio device by {} match: {} (searched for: {})",
            kind,
            matched_name.as_deref().unwrap_or(device_name),
            device_name
        );
        return Ok(device);
    }

    // No match found - provide helpful error with available devices
    let device_names: Vec<&str> = names.iter().filter_map(|n| n.as_deref()).collect();
    let available = if device_names.is_empty() {
        "No audio input devices found.".to_string()
    } else {
        format!(
            "Available devices:\n{}",
            device_names
                .iter()
                .map(|n| format!("  - {}", n))
                .collect::<Vec<_>>()
                .join("\n")
        )
    };

    Err(AudioError::DeviceNotFoundWithList {
        requested: device_name.to_string(),
        available,
    })
}

#[async_trait::async_trait]
impl AudioCapture for CpalCapture {
    async fn start(&mut self) -> Result<mpsc::Receiver<Vec<f32>>, AudioError> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

        // Find the device and its config before spawning the capture
        // thread. ALSA blocks forever here when a sound server's socket
        // exists but nothing answers, and this runs on the daemon's event
        // loop, so it gets a deadline and a thread of its own.
        let wanted = self.config.device.clone();
        let lookup = move || -> Result<(cpal::Device, cpal::SupportedStreamConfig), AudioError> {
            let host = cpal::default_host();
            let device = if wanted == "default" {
                host.default_input_device()
                    .ok_or_else(|| AudioError::DeviceNotFound("default".to_string()))?
            } else {
                find_audio_device(&host, &wanted)?
            };
            let config = device
                .default_input_config()
                .map_err(|e| AudioError::Connection(e.to_string()))?;
            Ok((device, config))
        };
        let timeout = super::devices::SOUND_SERVER_TIMEOUT;
        let (device, supported_config) = super::devices::bounded_async(timeout, lookup)
            .await
            .ok_or(AudioError::NoSoundServer(timeout.as_secs()))??;

        let device_name = device.name().unwrap_or_else(|_| "unknown".to_string());
        tracing::info!("Using audio device: {}", device_name);

        let source_sample_rate = supported_config.sample_rate().0;
        let source_channels = supported_config.channels() as usize;
        let target_sample_rate = self.config.sample_rate;
        let sample_format = supported_config.sample_format();

        tracing::debug!(
            "Device config: {} Hz, {} channel(s), format: {:?}",
            source_sample_rate,
            source_channels,
            sample_format
        );

        // Create channels
        let (chunk_tx, chunk_rx) = mpsc::channel(64);
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<CaptureCommand>();
        // The stream is built on the capture thread. Its outcome comes back
        // here so a device that refuses to open fails `start()` instead of
        // handing back a receiver that never yields a sample.
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(), String>>();

        // Shared state
        let samples = Arc::new(Mutex::new(CapturedAudio::default()));
        let samples_clone = samples.clone();

        let stop_delay =
            std::time::Duration::from_millis(self.config.stop_delay_ms.min(1000) as u64);

        // Spawn audio capture thread
        let thread_handle = thread::spawn(move || {
            // Build stream config
            let stream_config = cpal::StreamConfig {
                channels: supported_config.channels(),
                sample_rate: supported_config.sample_rate(),
                buffer_size: cpal::BufferSize::Default,
            };

            // A stream error is terminal for that stream: cpal will deliver no
            // further callbacks. Logging alone left capture silently dead
            // until the daemon restarted, which is what a USB or Bluetooth
            // microphone disconnect looks like in practice (#642).
            //
            // The flag is read by `is_stream_dead` so `start()` can rebuild
            // rather than hand back a stream that will never produce a sample.
            let stream_dead = Arc::new(AtomicBool::new(false));
            let stream_dead_for_cb = stream_dead.clone();
            let device_label = device_name.clone();
            let err_fn = move |err| {
                tracing::error!("Audio stream error, capture is now dead: {}", err);
                stream_dead_for_cb.store(true, Ordering::SeqCst);
            };

            // One resampler for the life of the stream, shared with the stop
            // path so its delay line can be drained.
            let resampler: Arc<Mutex<Option<super::resampler::StreamResampler>>> =
                Arc::new(Mutex::new(if source_sample_rate == target_sample_rate {
                    None
                } else {
                    match super::resampler::StreamResampler::new(
                        source_sample_rate,
                        target_sample_rate,
                    ) {
                        Ok(r) => Some(r),
                        Err(e) => {
                            tracing::error!("{e}; capture will run without rate conversion");
                            None
                        }
                    }
                }));
            let resampler_for_stop = resampler.clone();

            // Create the input stream based on sample format
            let make_params = || StreamBuildParams {
                samples: samples_clone.clone(),
                tx: chunk_tx.clone(),
                source_channels,
                resampler: resampler.clone(),
            };

            let stream_result = match sample_format {
                cpal::SampleFormat::F32 => {
                    build_stream::<f32>(&device, &stream_config, make_params(), err_fn)
                }
                cpal::SampleFormat::I16 => {
                    build_stream::<i16>(&device, &stream_config, make_params(), err_fn)
                }
                cpal::SampleFormat::U16 => {
                    build_stream::<u16>(&device, &stream_config, make_params(), err_fn)
                }
                format => {
                    let _ = ready_tx.send(Err(format!("unsupported sample format {format:?}")));
                    return;
                }
            };

            let stream = match stream_result {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("could not open the input stream: {e}")));
                    return;
                }
            };

            if let Err(e) = stream.play() {
                let _ = ready_tx.send(Err(format!("could not start the input stream: {e}")));
                return;
            }
            let _ = ready_tx.send(Ok(()));

            tracing::debug!("Audio capture thread started");

            // Handle commands in a loop
            loop {
                match cmd_rx.recv() {
                    Ok(CaptureCommand::Stop(response_tx)) => {
                        // The stop command can arrive before the device has
                        // delivered the final spoken samples to the callback.
                        // Keep the stream alive for the configured capture margin.
                        thread::sleep(stop_delay);
                        // Pause before dropping. On macOS, cpal 0.15 keeps a
                        // clone of a non-default device's stream inside its
                        // own disconnect listener, so dropping it alone never
                        // stops the AudioUnit: the callback keeps appending to
                        // `samples` after every recording and the daemon grows
                        // without bound.
                        let _ = stream.pause();
                        drop(stream);

                        // A stream error is terminal: cpal stops delivering
                        // callbacks, so whatever was captured before the error
                        // is all there is. Saying so beats handing back a
                        // truncated recording as though it were complete
                        // (#642).
                        if stream_dead.load(Ordering::SeqCst) {
                            tracing::error!(
                                "Audio device '{}' failed during this recording; \
                                 the transcript will be short or empty. \
                                 Reconnect the device and record again.",
                                device_label
                            );
                        }

                        // Drain whatever the resampler still holds. Its delay
                        // line is a chunk deep, so skipping this drops the end
                        // of every recording.
                        if let Ok(mut guard) = resampler_for_stop.lock() {
                            if let Some(r) = guard.as_mut() {
                                let tail = r.flush();
                                if !tail.is_empty() {
                                    if let Ok(mut s) = samples_clone.lock() {
                                        s.record_chunk(tail, &chunk_tx);
                                    }
                                }
                            }
                        }

                        // All callbacks have stopped. Flush queue overflow from
                        // this non-real-time thread before closing the sender.
                        // Taken, not cloned: a long recording is large, and on
                        // macOS a leaked stream closure can still hold this
                        // buffer, so leave it empty.
                        let (collected, pending) = samples_clone.lock().unwrap().finish();
                        // Acknowledge microphone shutdown before draining audio;
                        // backend backpressure is not a microphone-stop timeout.
                        let _ = response_tx.send(collected);
                        if !pending.is_empty() {
                            let _ = chunk_tx.blocking_send(pending);
                        }
                        break;
                    }
                    Ok(CaptureCommand::GetSamples(response_tx)) => {
                        // Get and clear current samples (for continuous recording)
                        let samples = {
                            let mut guard = samples_clone.lock().unwrap();
                            std::mem::take(&mut guard.recorded)
                        };
                        let _ = response_tx.send(samples);
                    }
                    Err(_) => {
                        // Channel closed, exit thread. Pause for the same
                        // reason as Stop: drop alone may not stop the unit.
                        tracing::debug!("Command channel closed");
                        let _ = stream.pause();
                        break;
                    }
                }
            }

            tracing::debug!("Audio capture thread stopped");
        });

        match tokio::time::timeout(STREAM_READY_TIMEOUT, ready_rx).await {
            Ok(Ok(Err(message))) => {
                let _ = thread_handle.join();
                return Err(AudioError::StreamError(message));
            }
            Ok(Err(_)) => {
                let _ = thread_handle.join();
                return Err(AudioError::StreamError(
                    "the capture thread exited before the stream started".to_string(),
                ));
            }
            // A slow backend keeps the old behaviour: carry on and let the
            // stream deliver samples when it comes up.
            Err(_) => tracing::warn!(
                "Audio stream not confirmed after {:?}; continuing",
                STREAM_READY_TIMEOUT
            ),
            Ok(Ok(Ok(()))) => {}
        }

        self.cmd_tx = Some(cmd_tx);
        self.thread_handle = Some(thread_handle);

        Ok(chunk_rx)
    }

    async fn stop(&mut self) -> Result<Vec<f32>, AudioError> {
        // Send stop command and get samples back
        let samples = if let Some(cmd_tx) = self.cmd_tx.take() {
            let (response_tx, response_rx) = oneshot::channel();

            if cmd_tx.send(CaptureCommand::Stop(response_tx)).is_ok() {
                // Wait for response (with generous timeout so load-induced
                // audio-thread teardown delays do not discard recordings, #914)
                const STOP_TIMEOUT_SECS: u32 = 10;
                match tokio::time::timeout(
                    std::time::Duration::from_secs(u64::from(STOP_TIMEOUT_SECS)),
                    response_rx,
                )
                .await
                {
                    Ok(Ok(samples)) => samples,
                    Ok(Err(_)) => {
                        return Err(AudioError::StreamError("Channel closed".to_string()))
                    }
                    Err(_) => {
                        tracing::warn!(
                            "Timed out after {}s waiting for audio capture thread to stop",
                            STOP_TIMEOUT_SECS
                        );
                        return Err(AudioError::Timeout(STOP_TIMEOUT_SECS));
                    }
                }
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // Wait for thread to finish
        if let Some(handle) = self.thread_handle.take() {
            // The capture thread may be flushing queue overflow. Keep async
            // consumers running while waiting for that thread to finish.
            let _ = tokio::task::spawn_blocking(move || handle.join()).await;
        }

        let duration_secs = samples.len() as f32 / self.config.sample_rate as f32;
        tracing::info!(
            "Audio capture stopped: {} samples ({:.2}s)",
            samples.len(),
            duration_secs
        );

        if samples.is_empty() {
            return Err(AudioError::EmptyRecording);
        }

        Ok(samples)
    }

    async fn get_samples(&mut self) -> Vec<f32> {
        // Get current samples without stopping
        if let Some(ref cmd_tx) = self.cmd_tx {
            let (response_tx, response_rx) = oneshot::channel();

            if cmd_tx.send(CaptureCommand::GetSamples(response_tx)).is_ok() {
                // Wait for response (with short timeout)
                match tokio::time::timeout(std::time::Duration::from_millis(500), response_rx).await
                {
                    Ok(Ok(samples)) => return samples,
                    Ok(Err(_)) => {
                        tracing::warn!("get_samples: channel closed");
                    }
                    Err(_) => {
                        tracing::warn!("get_samples: timeout");
                    }
                }
            }
        }
        Vec::new()
    }
}

/// Build an input stream for a specific sample type
fn build_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    params: StreamBuildParams,
    err_fn: impl Fn(cpal::StreamError) + Send + 'static,
) -> Result<cpal::Stream, AudioError>
where
    T: cpal::Sample + cpal::SizedSample + Send + 'static,
    f32: cpal::FromSample<T>,
{
    use cpal::traits::DeviceTrait;

    let StreamBuildParams {
        samples,
        tx,
        source_channels,
        resampler,
        ..
    } = params;

    let stream = device
        .build_input_stream(
            config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                // Convert to f32 and mix to mono
                let mono_f32: Vec<f32> = data
                    .chunks(source_channels)
                    .map(|frame| {
                        let sum: f32 = frame
                            .iter()
                            .map(|&s| <f32 as cpal::FromSample<T>>::from_sample_(s))
                            .sum();
                        sum / source_channels as f32
                    })
                    .collect();

                // Resample if needed. The resampler is stateful and lives as
                // long as the stream: converting each callback independently
                // reset the read position ~100 times a second and produced a
                // discontinuity at every chunk boundary (#641).
                let resampled = match resampler.lock() {
                    Ok(mut r) => match r.as_mut() {
                        Some(r) => r.push(&mono_f32),
                        None => mono_f32,
                    },
                    Err(_) => mono_f32,
                };

                if let Ok(mut guard) = samples.lock() {
                    guard.record_chunk(resampled, &tx);
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| AudioError::StreamError(e.to_string()))?;

    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::super::resampler::resample_buffer;
    use super::*;

    // These moved off the removed linear-interpolation `resample()` and onto
    // the band-limited path (#641). They cover very short inputs, which is a
    // real case: a recording shorter than one FFT chunk still has to come out
    // the other side.

    #[tokio::test]
    async fn full_capture_queue_retries_samples_in_order() {
        let (tx, mut rx) = mpsc::channel(1);
        let mut audio = CapturedAudio::default();
        for i in 1..=3 {
            audio.record_chunk(vec![i as f32], &tx);
        }
        assert_eq!(rx.recv().await.unwrap(), vec![1.0]);
        audio.record_chunk(vec![4.0], &tx);
        assert_eq!(rx.recv().await.unwrap(), vec![2.0, 3.0, 4.0]);
        let (recorded, pending) = audio.finish();
        assert_eq!(recorded, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(pending.is_empty());
    }

    #[tokio::test]
    async fn closed_chunk_receiver_keeps_batch_recording_without_pending_audio() {
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        let mut audio = CapturedAudio::default();
        audio.record_chunk(vec![1.0, 2.0], &tx);
        let (recorded, pending) = audio.finish();
        assert_eq!(recorded, vec![1.0, 2.0]);
        assert!(pending.is_empty());
    }

    #[tokio::test]
    async fn draining_recorded_samples_preserves_pending_stream_audio() {
        let (tx, mut rx) = mpsc::channel(1);
        let mut audio = CapturedAudio::default();
        audio.record_chunk(vec![1.0], &tx);
        audio.record_chunk(vec![2.0], &tx);
        assert_eq!(std::mem::take(&mut audio.recorded), vec![1.0, 2.0]);
        assert_eq!(rx.recv().await.unwrap(), vec![1.0]);
        audio.record_chunk(vec![3.0], &tx);
        assert_eq!(rx.recv().await.unwrap(), vec![2.0, 3.0]);
        assert_eq!(audio.finish(), (vec![3.0], Vec::new()));
    }

    // No microphone is opened. Exercise the real async stop method with a
    // capture-thread stand-in that must flush a full channel before exiting.
    // A synchronous thread.join() here would deadlock this current-thread runtime.
    #[tokio::test]
    async fn stop_flushes_overflow_without_blocking_async_consumers() {
        let (chunk_tx, mut chunk_rx) = mpsc::channel(1);
        chunk_tx.send(vec![1.0]).await.unwrap();
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let worker = thread::spawn(move || {
            let CaptureCommand::Stop(response_tx) = cmd_rx.recv().unwrap() else {
                panic!("expected stop command");
            };
            response_tx.send(vec![1.0, 2.0, 3.0]).unwrap();
            chunk_tx.blocking_send(vec![2.0, 3.0]).unwrap();
        });
        let mut capture = CpalCapture::new(&AudioConfig::default()).unwrap();
        capture.cmd_tx = Some(cmd_tx);
        capture.thread_handle = Some(worker);
        let consumer = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            let mut received = Vec::new();
            while let Some(chunk) = chunk_rx.recv().await {
                received.extend(chunk);
            }
            received
        });
        let recorded = capture.stop().await.unwrap();
        assert_eq!(consumer.await.unwrap(), recorded);
        assert_eq!(recorded, vec![1.0, 2.0, 3.0]);
        assert!(capture.thread_handle.is_none());
    }

    #[test]
    fn test_resample_same_rate() {
        let samples = vec![1.0, 2.0, 3.0, 4.0];
        let result = resample_buffer(&samples, 16000, 16000);
        assert_eq!(result, samples);
    }

    #[test]
    fn test_resample_downsample() {
        let samples = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let result = resample_buffer(&samples, 48000, 16000);
        // 48000 -> 16000 is 3:1, so 8 samples land around 3.
        assert!(
            result.len() >= 2 && result.len() <= 4,
            "expected about 3 samples, got {}",
            result.len()
        );
    }

    #[test]
    fn test_resample_upsample() {
        let samples = vec![1.0, 2.0];
        let result = resample_buffer(&samples, 8000, 16000);
        assert_eq!(result.len(), 4);
    }

    #[test]
    fn test_resample_empty() {
        let samples: Vec<f32> = vec![];
        assert!(resample_buffer(&samples, 48000, 16000).is_empty());
    }

    #[test]
    fn select_device_index_prefers_exact_then_ci_then_substring() {
        let names = vec![
            Some("plughw:CARD=DuoCast,DEV=0".to_string()),
            Some("hw:CARD=DuoCast,DEV=0".to_string()),
            None,
            Some("default".to_string()),
        ];

        assert_eq!(
            super::select_device_index(&names, "hw:CARD=DuoCast,DEV=0"),
            Some((1, "exact"))
        );
        assert_eq!(
            super::select_device_index(&names, "HW:CARD=duocast,dev=0"),
            Some((1, "case-insensitive"))
        );
        assert_eq!(
            super::select_device_index(&names, "duocast"),
            Some((0, "substring"))
        );
        assert_eq!(super::select_device_index(&names, "nonexistent"), None);
    }
}
