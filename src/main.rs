// Copyright (c) 2026 Xiaomi Corporation
//
// This program records microphone audio and converts speech to text in real-time.
// Recognized text is saved to record.txt (with timestamps) and also displayed on the console.
//
// Based on sherpa-onnx streaming Zipformer microphone example.
// See https://github.com/k2-fsa/sherpa-onnx for more details.

use anyhow::Result;
use chrono::Local;
use clap::Parser;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use sherpa_onnx::{
    DisplayManager, KeywordSpotter, KeywordSpotterConfig, OnlineRecognizer, OnlineRecognizerConfig,
};
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::mpsc;

const ENCODER: &str =
    "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/encoder-epoch-99-avg-1.onnx";
const DECODER: &str =
    "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/decoder-epoch-99-avg-1.onnx";
const JOINER: &str =
    "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/joiner-epoch-99-avg-1.onnx";
const TOKENS: &str = "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tokens.txt";

const KWS_ENCODER: &str =
    "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01-mobile/encoder-epoch-12-avg-2-chunk-16-left-64.onnx";
const KWS_DECODER: &str =
    "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01-mobile/decoder-epoch-12-avg-2-chunk-16-left-64.onnx";
const KWS_JOINER: &str =
    "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01-mobile/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx";
const KWS_TOKENS: &str = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01-mobile/tokens.txt";
const KWS_KEYWORDS: &str = "kws_keywords.txt";

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long, default_value = ENCODER)]
    encoder: String,

    #[arg(long, default_value = DECODER)]
    decoder: String,

    #[arg(long, default_value = JOINER)]
    joiner: String,

    #[arg(long, default_value = TOKENS)]
    tokens: String,

    #[arg(long, default_value = KWS_ENCODER)]
    kws_encoder: String,

    #[arg(long, default_value = KWS_DECODER)]
    kws_decoder: String,

    #[arg(long, default_value = KWS_JOINER)]
    kws_joiner: String,

    #[arg(long, default_value = KWS_TOKENS)]
    kws_tokens: String,

    #[arg(long, default_value = KWS_KEYWORDS)]
    kws_keywords_file: String,

    #[arg(long, default_value = "cpu")]
    provider: String,

    #[arg(long, default_value_t = false)]
    debug: bool,

    #[arg(long, default_value_t = 3200)]
    chunk_size: usize,

    #[arg(long, default_value = "record.txt")]
    output: String,
}

fn list_input_devices(host: &cpal::Host) -> Result<cpal::Device> {
    let default_input = host.default_input_device();
    let default_name = default_input.as_ref().map(|d| d.name().unwrap_or_default());

    println!("Available input devices:");
    for device in host.input_devices()? {
        let name = device.name().unwrap_or("<unknown>".to_string());
        let mark = if Some(&name) == default_name.as_ref() {
            "*"
        } else {
            " "
        };
        println!("{} {}", mark, name);
    }

    let device = default_input.ok_or_else(|| anyhow::anyhow!("No default input device"))?;

    println!("\nUsing default device: {}", device.name()?);
    Ok(device)
}

fn setup_recognizer(args: &Args) -> OnlineRecognizer {
    let mut config = OnlineRecognizerConfig::default();
    config.model_config.transducer.encoder = Some(args.encoder.clone());
    config.model_config.transducer.decoder = Some(args.decoder.clone());
    config.model_config.transducer.joiner = Some(args.joiner.clone());
    config.model_config.tokens = Some(args.tokens.clone());
    config.model_config.provider = Some(args.provider.clone());
    config.model_config.debug = args.debug;
    config.enable_endpoint = true;
    config.decoding_method = Some("greedy_search".to_string());

    OnlineRecognizer::create(&config).expect("Failed to create OnlineRecognizer")
}

fn setup_keyword_spotter(args: &Args) -> KeywordSpotter {
    let mut config = KeywordSpotterConfig::default();
    config.model_config.transducer.encoder = Some(args.kws_encoder.clone());
    config.model_config.transducer.decoder = Some(args.kws_decoder.clone());
    config.model_config.transducer.joiner = Some(args.kws_joiner.clone());
    config.model_config.tokens = Some(args.kws_tokens.clone());
    config.model_config.provider = Some(args.provider.clone());
    config.model_config.debug = args.debug;
    config.keywords_file = Some(args.kws_keywords_file.clone());

    KeywordSpotter::create(&config).expect("Failed to create KeywordSpotter")
}

fn build_input_stream(device: &cpal::Device, tx: mpsc::Sender<Vec<f32>>) -> Result<cpal::Stream> {
    let supported = device.default_input_config()?;
    let config = supported.config();
    let sample_format = supported.sample_format();
    let channels = config.channels as usize;

    let err_fn = |err| eprintln!("Audio stream error: {:?}", err);

    println!(
        "Input format: {:?}, channels: {}, sample_rate: {}",
        sample_format, channels, config.sample_rate.0
    );

    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            &config,
            move |data: &[f32], _| {
                if data.is_empty() {
                    return;
                }

                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|frame| {
                        let sum: f32 = frame.iter().copied().sum();
                        sum / channels as f32
                    })
                    .collect();
                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,

        SampleFormat::I16 => device.build_input_stream(
            &config,
            move |data: &[i16], _| {
                if data.is_empty() {
                    return;
                }

                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|frame| {
                        let sum: f32 = frame.iter().map(|&s| s as f32 / i16::MAX as f32).sum();
                        sum / channels as f32
                    })
                    .collect();

                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,

        SampleFormat::U16 => device.build_input_stream(
            &config,
            move |data: &[u16], _| {
                if data.is_empty() {
                    return;
                }

                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|frame| {
                        let sum: f32 = frame
                            .iter()
                            .map(|&s| {
                                let centered = s as f32 - 32768.0;
                                centered / 32768.0
                            })
                            .sum();
                        sum / channels as f32
                    })
                    .collect();

                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,

        other => anyhow::bail!("Unsupported sample format: {:?}", other),
    };

    Ok(stream)
}

fn write_to_record(output_path: &str, text: &str) {
    let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
    let line = format!("[{}] {}\n", timestamp, text);

    print!("[RECORD] {}", line);

    match OpenOptions::new()
        .create(true)
        .append(true)
        .open(output_path)
    {
        Ok(mut file) => {
            if let Err(e) = file.write_all(line.as_bytes()) {
                eprintln!("Failed to write to record file: {}", e);
            }
        }
        Err(e) => {
            eprintln!("Failed to open record file: {}", e);
        }
    }
}

fn run_recognition_loop(
    rx: mpsc::Receiver<Vec<f32>>,
    kws: &KeywordSpotter,
    recognizer: &OnlineRecognizer,
    chunk_size: usize,
    sample_rate: i32,
    output_path: &str,
) {
    let kws_stream = kws.create_stream();
    let mut asr_stream: Option<sherpa_onnx::OnlineStream> = None;
    let mut display = DisplayManager::new();
    let mut buffer = Vec::<f32>::new();
    let mut kws_chunk_count: u64 = 0;

    println!("Listening for keyword... Say \"你好，小猫\" to start recording.\n");

    loop {
        match rx.recv() {
            Ok(samples) => {
                buffer.extend_from_slice(&samples);
            }
            Err(_) => {
                println!("\nAudio stream closed. Exiting.");
                break;
            }
        }

        while buffer.len() >= chunk_size {
            let chunk: Vec<f32> = buffer.drain(..chunk_size).collect();

            match asr_stream.as_mut() {
                Some(asr) => {
                    asr.accept_waveform(sample_rate, &chunk);

                    while recognizer.is_ready(asr) {
                        recognizer.decode(asr);

                        if let Some(result) = recognizer.get_result(asr) {
                            let text = result.text;
                            if !text.is_empty() {
                                display.update_text(&text);
                            }
                        }

                        if recognizer.is_endpoint(asr) {
                            if let Some(result) = recognizer.get_result(asr) {
                                let text = result.text;
                                if !text.is_empty() {
                                    display.finalize_sentence();
                                    write_to_record(output_path, &text);
                                }
                            }
                            recognizer.reset(asr);
                        }
                    }

                    display.render();
                }
                None => {
                    kws_stream.accept_waveform(sample_rate, &chunk);

                    while kws.is_ready(&kws_stream) {
                        kws.decode(&kws_stream);

                        if let Some(result) = kws.get_result(&kws_stream) {
                            if !result.keyword.is_empty() {
                                println!(
                                    "\n[KWS] Keyword detected: {}\n",
                                    result.keyword
                                );
                                println!("Starting ASR recording...\n");
                                asr_stream = Some(recognizer.create_stream());
                                break;
                            }
                        }
                    }

                    kws_chunk_count += 1;
                    if kws_chunk_count % 150 == 0 {
                        kws.reset(&kws_stream);
                    }
                }
            }
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let host = cpal::default_host();

    let device = list_input_devices(&host)?;

    let supported = device.default_input_config()?;
    let sample_rate = supported.sample_rate().0 as i32;

    let kws = setup_keyword_spotter(&args);
    let recognizer = setup_recognizer(&args);

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let audio_stream = build_input_stream(&device, tx)?;
    audio_stream.play()?;

    println!(
        "Streaming microphone ASR with KWS gate...\nRecording to: {}\nPress Ctrl+C to stop.",
        args.output
    );

    run_recognition_loop(
        rx,
        &kws,
        &recognizer,
        args.chunk_size,
        sample_rate,
        &args.output,
    );

    Ok(())
}
