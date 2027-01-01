import AVFoundation
import Foundation
import NaturalLanguage
import Speech
import UIKit

/// Fully offline on-device voice recognition (`SFSpeechRecognizer`) and neural speech synthesis
/// (`MochiVoiceEngine` via PiperPlus Tsukuyomi-chan + MochiUniversalNeuralVoiceRouter S11, zero OS fallback).
@MainActor
public final class VoiceController: NSObject, ObservableObject {
    @Published public var isListening = false
    @Published public var isSpeaking = false
    @Published public var liveTranscript = ""
    @Published public var voiceError: String?

    private let recognizer = SFSpeechRecognizer()
    private let micAudioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?

    private let neuralVoice = MochiVoiceEngine()
    private let playbackEngine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private var playbackFormatSampleRate: Double = 0
    private var speechGeneration: UInt64 = 0
    private var lastSynthTask: Task<Void, Never>?
    private var scheduledBuffersCount = 0

    // Zero OS/Siri fallback: neural-only Tsukuyomi-chan via MochiUniversalNeuralVoiceRouter (S11).
    private var spokenOffset = 0
    private var completionHandler: ((String) -> Void)?
    private var didDeliverResult = false
    private var memoryObserver: NSObjectProtocol?

    public override init() {
        super.init()
        playbackEngine.attach(playerNode)
        memoryObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.unloadNeuralEngine()
            }
        }
    }

    deinit {
        if let memoryObserver {
            NotificationCenter.default.removeObserver(memoryObserver)
        }
    }

    public func unloadNeuralEngine() {
        neuralVoice.unload()
    }

    public func requestPermissions() async -> Bool {
        let micOK = await withCheckedContinuation { cont in
            AVAudioApplication.requestRecordPermission { granted in
                cont.resume(returning: granted)
            }
        }
        let speechOK = await withCheckedContinuation { cont in
            SFSpeechRecognizer.requestAuthorization { status in
                cont.resume(returning: status == .authorized)
            }
        }
        if !micOK || !speechOK {
            voiceError = "Allow Microphone and Speech Recognition in Settings to talk hands-free."
        } else {
            voiceError = nil
        }
        return micOK && speechOK
    }

    public func startListening(onCompleted: @escaping (String) -> Void) async {
        stopSpeaking()
        guard !isListening else { return }
        voiceError = nil
        let ok = await requestPermissions()
        guard ok else { return }
        guard let recognizer, recognizer.isAvailable else {
            voiceError = "On-device speech recognition is currently unavailable."
            return
        }

        do {
            let session = AVAudioSession.sharedInstance()
            #if compiler(>=6.2)
            let catOpts: AVAudioSession.CategoryOptions = [.defaultToSpeaker, .allowBluetoothHFP]
            #else
            let catOpts: AVAudioSession.CategoryOptions = [.defaultToSpeaker, .allowBluetooth]
            #endif
            try session.setCategory(.playAndRecord, mode: .measurement, options: catOpts)
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let inputNode = micAudioEngine.inputNode
            let format = inputNode.outputFormat(forBus: 0)
            guard format.sampleRate > 0, format.channelCount > 0 else {
                voiceError = "Audio input route is unavailable."
                return
            }

            let req = SFSpeechAudioBufferRecognitionRequest()
            req.shouldReportPartialResults = true
            if recognizer.supportsOnDeviceRecognition {
                req.requiresOnDeviceRecognition = true
            }
            self.recognitionRequest = req
            self.liveTranscript = ""
            self.completionHandler = onCompleted
            self.didDeliverResult = false
            self.isListening = true

            inputNode.removeTap(onBus: 0)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak req] buffer, _ in
                req?.append(buffer)
            }
            micAudioEngine.prepare()
            try micAudioEngine.start()

            recognitionTask = recognizer.recognitionTask(with: req) { [weak self] result, error in
                Task { @MainActor in
                    guard let self else { return }
                    if let res = result {
                        self.liveTranscript = res.bestTranscription.formattedString
                        if res.isFinal {
                            self.finishListening(deliver: true)
                        }
                    } else if error != nil {
                        self.finishListening(deliver: !self.liveTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                }
            }
        } catch {
            voiceError = error.localizedDescription
            finishListening(deliver: false)
        }
    }

    public func stopListening() {
        finishListening(deliver: true)
    }

    private func deactivateAudioSessionIfIdle() {
        guard !isListening, !isSpeaking else { return }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func finishListening(deliver: Bool) {
        if micAudioEngine.isRunning {
            micAudioEngine.stop()
        }
        micAudioEngine.inputNode.removeTap(onBus: 0)
        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.finish()
        recognitionTask = nil
        isListening = false
        deactivateAudioSessionIfIdle()

        if deliver && !didDeliverResult {
            didDeliverResult = true
            let text = liveTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
            let cb = completionHandler
            completionHandler = nil
            liveTranscript = ""
            if !text.isEmpty {
                cb?(text)
            }
        } else {
            completionHandler = nil
            liveTranscript = ""
        }
    }

    public func beginStreamingSpeech() {
        stopSpeaking()
        spokenOffset = 0
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        try? session.setActive(true)
    }

    public func feedStreamingSpeech(_ fullVisibleText: String, finished: Bool) {
        if spokenOffset < 0 || spokenOffset > fullVisibleText.count {
            spokenOffset = max(0, min(spokenOffset, fullVisibleText.count))
        }
        guard fullVisibleText.count > spokenOffset else {
            if finished { flushRemainingSpeech(fullVisibleText) }
            return
        }
        let startIdx = fullVisibleText.index(fullVisibleText.startIndex, offsetBy: spokenOffset)
        let pending = String(fullVisibleText[startIdx...])
        let termScalars: Set<UInt32> = [0x002E, 0x0021, 0x003F, 0x000A, 0x3002, 0xFF01, 0xFF1F, 0x061F, 0x0964]
        if let endDot = pending.lastIndex(where: { ch in ch.unicodeScalars.contains { termScalars.contains($0.value) } }) {
            let sliceEnd = fullVisibleText.index(
                startIdx,
                offsetBy: pending.distance(from: pending.startIndex, to: endDot) + 1
            )
            let chunk = String(fullVisibleText[startIdx..<sliceEnd]).trimmingCharacters(in: .whitespacesAndNewlines)
            spokenOffset = fullVisibleText.distance(from: fullVisibleText.startIndex, to: sliceEnd)
            enqueueUtterance(chunk)
        }
        if finished {
            flushRemainingSpeech(fullVisibleText)
        }
    }

    private func flushRemainingSpeech(_ fullVisibleText: String) {
        if spokenOffset < 0 || spokenOffset > fullVisibleText.count {
            spokenOffset = max(0, min(spokenOffset, fullVisibleText.count))
        }
        guard spokenOffset < fullVisibleText.count else { return }
        let startIdx = fullVisibleText.index(fullVisibleText.startIndex, offsetBy: spokenOffset)
        let rem = String(fullVisibleText[startIdx...]).trimmingCharacters(in: .whitespacesAndNewlines)
        spokenOffset = fullVisibleText.count
        if !rem.isEmpty { enqueueUtterance(rem) }
    }

    private func cleanForSpeech(_ raw: String) -> String {
        var cleaned = raw
        let stripPatterns = [
            "(?is)```[\\s\\S]*?```",
            "(?is)<svg\\b[\\s\\S]*?</svg>",
            "(?m)^#{1,6}\\s+",
            "\\*\\*|__|~~|`",
        ]
        for pattern in stripPatterns {
            cleaned = cleaned.replacingOccurrences(of: pattern, with: " ", options: .regularExpression)
        }
        return cleaned
            .replacingOccurrences(of: #"\[([^\]]+)\]\([^)]+\)"#, with: "$1", options: .regularExpression)
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func enqueueUtterance(_ raw: String) {
        let cleaned = cleanForSpeech(raw)
        guard !cleaned.isEmpty else { return }

        if neuralVoice.isVoiceModelAvailable {
            enqueueNeuralSpeech(cleaned)
        } else {
            voiceError = "Neural voice model missing in Documents/Voice (zero OS fallback)."
            if scheduledBuffersCount == 0 { isSpeaking = false }
        }
    }

    private func enqueueNeuralSpeech(_ text: String) {
        let gen = speechGeneration
        isSpeaking = true
        let prevTask = lastSynthTask
        let task = Task { [weak self] in
            if let prevTask {
                await prevTask.value
            }
            guard let self, !Task.isCancelled, self.speechGeneration == gen else { return }
            if let audio = await self.neuralVoice.synthesize(text) {
                guard !Task.isCancelled, self.speechGeneration == gen else { return }
                self.scheduleAudioBuffer(audio, generation: gen)
            } else {
                guard !Task.isCancelled, self.speechGeneration == gen else { return }
                self.voiceError = "Neural voice synthesis failed (zero OS fallback)."
                if self.scheduledBuffersCount == 0 { self.isSpeaking = false }
            }
        }
        lastSynthTask = task
    }

    private func scheduleAudioBuffer(_ audio: MochiVoiceEngine.SynthesizedAudio, generation gen: UInt64) {
        guard speechGeneration == gen, !audio.samples.isEmpty else { return }
        guard let format = AVAudioFormat(standardFormatWithSampleRate: audio.sampleRate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.samples.count)) else {
            return
        }
        buffer.frameLength = AVAudioFrameCount(audio.samples.count)
        if let ch = buffer.floatChannelData?[0] {
            audio.samples.withUnsafeBufferPointer { src in
                if let base = src.baseAddress {
                    ch.update(from: base, count: audio.samples.count)
                }
            }
        }

        if playbackFormatSampleRate != audio.sampleRate {
            if playbackEngine.isRunning {
                playerNode.stop()
                playbackEngine.stop()
            }
            playbackEngine.disconnectNodeOutput(playerNode)
            playbackEngine.connect(playerNode, to: playbackEngine.mainMixerNode, format: format)
            playbackFormatSampleRate = audio.sampleRate
        }

        if !playbackEngine.isRunning {
            do {
                playbackEngine.prepare()
                try playbackEngine.start()
            } catch {
                voiceError = "Audio playback engine start failed (zero OS fallback)."
                if scheduledBuffersCount == 0 { isSpeaking = false }
                return
            }
        }

        scheduledBuffersCount += 1
        isSpeaking = true
        playerNode.scheduleBuffer(buffer) { [weak self] in
            Task { @MainActor in
                guard let self, self.speechGeneration == gen else { return }
                self.scheduledBuffersCount = max(0, self.scheduledBuffersCount - 1)
                if self.scheduledBuffersCount == 0 {
                    self.isSpeaking = false
                    self.deactivateAudioSessionIfIdle()
                }
            }
        }
        if !playerNode.isPlaying {
            playerNode.play()
        }
    }

    public func stopSpeaking() {
        speechGeneration &+= 1
        lastSynthTask?.cancel()
        lastSynthTask = nil
        scheduledBuffersCount = 0
        if playerNode.isPlaying {
            playerNode.stop()
        }
        if playbackEngine.isRunning {
            playbackEngine.stop()
        }
        playbackFormatSampleRate = 0
        isSpeaking = false
        deactivateAudioSessionIfIdle()
    }
}
