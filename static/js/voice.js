const startButton = document.querySelector("#start-recording");
const stopButton = document.querySelector("#stop-recording");
const analyzeButton = document.querySelector("#analyze-voice");
const statusMessage = document.querySelector("#recording-status");
const analysisStatus = document.querySelector("#analysis-status");
const audioPlayer = document.querySelector("#voice-player");
const fileInput = document.querySelector("#audio-file");
const downloadLink = document.querySelector("#download-recording");
const analyzeForm = document.querySelector("#voice-analysis-form");
const analysisResult = document.querySelector("#voice-analysis-result");

let recorder;
let activeStream;
let chunks = [];
let currentUrl;
let currentWav;

function encodeWav(samples, sampleRate) {
    const bytesPerSample = 2;
    const dataSize = samples.length * bytesPerSample;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);
    const writeText = (offset, text) => {
        for (let index = 0; index < text.length; index += 1) {
            view.setUint8(offset + index, text.charCodeAt(index));
        }
    };

    writeText(0, "RIFF");
    view.setUint32(4, 36 + dataSize, true);
    writeText(8, "WAVE");
    writeText(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * bytesPerSample, true);
    view.setUint16(32, bytesPerSample, true);
    view.setUint16(34, 16, true);
    writeText(36, "data");
    view.setUint32(40, dataSize, true);

    for (let index = 0; index < samples.length; index += 1) {
        const sample = Math.max(-1, Math.min(1, samples[index]));
        view.setInt16(
            44 + index * bytesPerSample,
            sample < 0 ? sample * 32768 : sample * 32767,
            true,
        );
    }

    return new Blob([buffer], { type: "audio/wav" });
}

async function resampleToMono(audioBuffer, targetRate) {
    const OfflineAudioContextClass = window.OfflineAudioContext
        || window.webkitOfflineAudioContext;
    if (!OfflineAudioContextClass) {
        throw new Error("This browser cannot resample audio for WAV conversion.");
    }

    const sourceRate = audioBuffer.sampleRate;
    const targetLength = Math.round(audioBuffer.length * targetRate / sourceRate);
    const offlineContext = new OfflineAudioContextClass(1, targetLength, targetRate);
    const source = offlineContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(offlineContext.destination);
    source.start();
    const resampled = await offlineContext.startRendering();
    return resampled.getChannelData(0);
}

async function convertToWav(sourceBlob) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
        throw new Error("This browser cannot decode audio for WAV conversion.");
    }

    const audioContext = new AudioContextClass();
    try {
        const audioBuffer = await audioContext.decodeAudioData(
            await sourceBlob.arrayBuffer(),
        );
        if (audioBuffer.duration < 1 || audioBuffer.duration > 25) {
            throw new Error("Choose a clear voice sample from 1 to 25 seconds.");
        }
        return encodeWav(await resampleToMono(audioBuffer, 16000), 16000);
    } finally {
        await audioContext.close();
    }
}

function showAudio(blob, filename) {
    if (currentUrl) {
        URL.revokeObjectURL(currentUrl);
    }
    currentUrl = URL.createObjectURL(blob);
    audioPlayer.src = currentUrl;
    audioPlayer.hidden = false;
    downloadLink.href = currentUrl;
    downloadLink.download = filename;
    downloadLink.hidden = false;
}

async function prepareAudio(sourceBlob) {
    analyzeButton.disabled = true;
    currentWav = null;
    analysisStatus.textContent = "Converting audio to mono PCM WAV...";
    try {
        currentWav = await convertToWav(sourceBlob);
        showAudio(currentWav, "parkinsoncare-voice-note.wav");
        analyzeButton.disabled = false;
        analysisStatus.textContent = "WAV is ready. Select Analyze Voice to upload it for temporary analysis.";
    } catch (error) {
        analysisStatus.textContent = error instanceof Error
            ? error.message
            : "Could not convert this audio. Try a WAV, MP3, or WebM recording.";
    }
}

startButton.addEventListener("click", async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
        statusMessage.textContent = "This browser does not support local audio recording. Choose an audio file instead.";
        return;
    }

    try {
        activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        chunks = [];
        recorder = new MediaRecorder(activeStream);
        recorder.addEventListener("dataavailable", (event) => {
            if (event.data.size > 0) chunks.push(event.data);
        });
        recorder.addEventListener("stop", async () => {
            const recording = new Blob(chunks, {
                type: recorder.mimeType || "audio/webm",
            });
            if (recording.size > 0) {
                statusMessage.textContent = "Recording captured. Converting it to WAV in this browser.";
                await prepareAudio(recording);
            } else {
                statusMessage.textContent = "No audio was captured. Please try recording again.";
            }
            activeStream.getTracks().forEach((track) => track.stop());
            activeStream = null;
        });
        recorder.start();
        startButton.disabled = true;
        stopButton.disabled = false;
        statusMessage.textContent = "Recording locally. Select Stop recording when finished.";
    } catch (error) {
        if (activeStream) {
            activeStream.getTracks().forEach((track) => track.stop());
            activeStream = null;
        }
        statusMessage.textContent = error.name === "NotAllowedError"
            ? "Microphone permission was denied. Allow access in browser settings to record."
            : "Could not start recording. Check that a microphone is available and try again.";
        startButton.disabled = false;
        stopButton.disabled = true;
    }
});

stopButton.addEventListener("click", () => {
    if (recorder && recorder.state === "recording") recorder.stop();
    startButton.disabled = false;
    stopButton.disabled = true;
});

fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) {
        statusMessage.textContent = "Selected audio will be converted to WAV in this browser.";
        prepareAudio(file);
    }
});

analyzeButton.addEventListener("click", async () => {
    if (!currentWav) {
        analysisStatus.textContent = "Choose or record audio before analysis.";
        return;
    }

    analyzeButton.disabled = true;
    analysisStatus.textContent = "Uploading WAV for analysis…";
    const formData = new FormData(analyzeForm);
    formData.set(
        "audio_file",
        new File([currentWav], "voice-note.wav", { type: "audio/wav" }),
    );
    try {
        const response = await fetch(analyzeForm.action, {
            method: "POST",
            body: formData,
            credentials: "same-origin",
        });
        const contentType = response.headers.get("content-type") || "";
        const result = contentType.includes("application/json")
            ? await response.json()
            : { error: "The server could not process this recording." };
        if (!response.ok) {
            throw new Error(result.error || "Voice analysis failed.");
        }

        document.querySelector("#voice-pitch").textContent
            = `${result.metrics.mean_pitch_hz.toFixed(1)} Hz`;
        document.querySelector("#voice-jitter").textContent
            = `${result.metrics.jitter_percent.toFixed(3)}%`;
        document.querySelector("#voice-shimmer").textContent
            = `${result.metrics.shimmer_percent.toFixed(3)}%`;
        document.querySelector("#voice-duration").textContent
            = `${result.metrics.duration_seconds.toFixed(2)} seconds`;
        document.querySelector("#voice-prediction").textContent
            = `Research dataset class ${result.prediction.model_class}`;
        document.querySelector("#voice-confidence").textContent
            = `Model-reported probability: ${(result.prediction.confidence * 100).toFixed(1)}% (not a medical-risk estimate).`;
        analysisResult.hidden = false;
        analysisStatus.textContent = "Analysis complete. The WAV itself was not stored.";
    } catch (error) {
        analysisStatus.textContent = error instanceof Error
            ? error.message
            : "Voice analysis failed. Please try again.";
    } finally {
        analyzeButton.disabled = false;
    }
});

window.addEventListener("beforeunload", () => {
    if (currentUrl) URL.revokeObjectURL(currentUrl);
    if (activeStream) activeStream.getTracks().forEach((track) => track.stop());
});
