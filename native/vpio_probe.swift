// What does VoiceProcessingIO (what a call uses) make of speech played into BlackHole 2ch used as its microphone?
// The answer depends on the system output: run once with a real device (speakers, TV) as output and once with
// BlackHole 16ch, and compare. No devices are switched by this program. Needs the microphone permission: run it from Terminal.
//   swiftc -O native/vpio_probe.swift -o build/vpio_probe && build/vpio_probe
import AudioToolbox
import CoreAudio
import Foundation

let system = AudioObjectID(kAudioObjectSystemObject)
func addr(_ s: AudioObjectPropertySelector, _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal)
    -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: s, mScope: scope, mElement: kAudioObjectPropertyElementMain)
}
func devices() -> [AudioObjectID] {
    var a = addr(kAudioHardwarePropertyDevices), size = UInt32(0)
    AudioObjectGetPropertyDataSize(system, &a, 0, nil, &size)
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / 4)
    AudioObjectGetPropertyData(system, &a, 0, nil, &size, &ids)
    return ids
}
func string(_ o: AudioObjectID, _ s: AudioObjectPropertySelector) -> String {
    var a = addr(s), size = UInt32(MemoryLayout<CFString?>.size)
    var r: Unmanaged<CFString>?
    guard AudioObjectGetPropertyData(o, &a, 0, nil, &size, &r) == noErr, let r else { return "" }
    return r.takeRetainedValue() as String
}
func uint(_ o: AudioObjectID, _ s: AudioObjectPropertySelector) -> UInt32 {
    var a = addr(s), v = UInt32(0), size = UInt32(4)
    AudioObjectGetPropertyData(o, &a, 0, nil, &size, &v)
    return v
}
func find(_ name: String) -> AudioObjectID? { devices().first { string($0, kAudioObjectPropertyName) == name } }
func fourcc(_ v: UInt32) -> String {
    String(bytes: [24, 16, 8, 0].map { UInt8((v >> $0) & 0xff) }, encoding: .ascii) ?? "?"
}

final class Meter {
    private let lock = NSLock()
    private var window: Float = 0, count = 0, peak: Float = 0
    private var windows: [Float] = []          // RMS of each 100 ms
    var recorded: [Float]?
    func add(_ p: UnsafePointer<Float>, _ n: Int, _ stride: Int = 1) {
        lock.lock(); defer { lock.unlock() }
        for i in 0..<n { recorded?.append(p[i * stride]) }
        for i in 0..<n {
            let x = p[i * stride]
            peak = max(peak, abs(x)); window += x * x; count += 1
            if count == 4800 { windows.append((window / 4800).squareRoot()); window = 0; count = 0 }
        }
    }
    func reset() { lock.lock(); window = 0; count = 0; peak = 0; windows = []; lock.unlock() }
    func report() -> String {
        lock.lock(); defer { lock.unlock() }
        func db(_ x: Float) -> String { x > 1e-7 ? String(format: "%.1f", 20 * log10(x)) : "-inf" }
        let active = windows.filter { $0 > 0.001 }
        let rms = active.isEmpty ? 0 : (active.map { $0 * $0 }.reduce(0, +) / Float(active.count)).squareRoot()
        return "peak \(db(peak)) dB, speech RMS \(db(rms)) dB, 100 ms windows with sound \(active.count)/\(windows.count)"
    }
}

/// Straight from the device, no processing.
final class Raw {
    let meter = Meter(), device: AudioObjectID
    var proc: AudioDeviceIOProcID?
    init(_ device: AudioObjectID) {
        self.device = device
        let meter = meter
        let status = AudioDeviceCreateIOProcIDWithBlock(&proc, device, nil) { _, input, _, _, _ in
            let list = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: input))
            guard let b = list.first, let d = b.mData else { return }
            let ch = Int(max(1, b.mNumberChannels))
            meter.add(d.assumingMemoryBound(to: Float.self), Int(b.mDataByteSize) / (4 * ch), ch)
        }
        if status != noErr || AudioDeviceStart(device, proc) != noErr { print("  raw: did not start") }
    }
    func stop() { AudioDeviceStop(device, proc); if let proc { AudioDeviceDestroyIOProcID(device, proc) } }
}

final class VPIO {
    var unit: AudioUnit!
    let meter = Meter()
    var errors = 0, lastError: OSStatus = 0
    var buffer = UnsafeMutablePointer<Float>.allocate(capacity: 16384)

    func check(_ s: OSStatus, _ what: String) -> Bool {
        if s != noErr { print("  VPIO \(what): OSStatus \(s)") }
        return s == noErr
    }
    func set<T>(_ p: AudioUnitPropertyID, _ scope: AudioUnitScope, _ el: AudioUnitElement, _ v: T, _ what: String) -> Bool {
        var v = v
        return check(AudioUnitSetProperty(unit, p, scope, el, &v, UInt32(MemoryLayout<T>.size)), what)
    }
    init?(input: AudioObjectID, output: AudioObjectID, bypass: Bool) {
        var desc = AudioComponentDescription(componentType: kAudioUnitType_Output,
                                             componentSubType: kAudioUnitSubType_VoiceProcessingIO,
                                             componentManufacturer: kAudioUnitManufacturer_Apple,
                                             componentFlags: 0, componentFlagsMask: 0)
        guard let c = AudioComponentFindNext(nil, &desc), AudioComponentInstanceNew(c, &unit) == noErr else { return nil }
        guard set(kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 1, input, "input"),
              set(kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, output, "output") else { return nil }
        let format = AudioStreamBasicDescription(
            mSampleRate: 48000, mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved,
            mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4, mChannelsPerFrame: 1, mBitsPerChannel: 32,
            mReserved: 0)
        _ = set(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, format, "input format")
        _ = set(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, format, "output format")
        _ = set(kAUVoiceIOProperty_BypassVoiceProcessing, kAudioUnitScope_Global, 0, UInt32(bypass ? 1 : 0), "bypass")
        let me = Unmanaged.passUnretained(self).toOpaque()
        let heard = AURenderCallbackStruct(inputProc: { ref, flags, time, _, frames, _ in
            let v = Unmanaged<VPIO>.fromOpaque(ref).takeUnretainedValue()
            var list = AudioBufferList(mNumberBuffers: 1, mBuffers: AudioBuffer(
                mNumberChannels: 1, mDataByteSize: frames * 4, mData: UnsafeMutableRawPointer(v.buffer)))
            let s = AudioUnitRender(v.unit, flags, time, 1, frames, &list)
            if s == noErr { v.meter.add(v.buffer, Int(frames)) } else { v.errors += 1; v.lastError = s }
            return noErr
        }, inputProcRefCon: me)
        let silent = AURenderCallbackStruct(inputProc: { _, _, _, _, _, data in
            for b in UnsafeMutableAudioBufferListPointer(data!) { memset(b.mData, 0, Int(b.mDataByteSize)) }
            return noErr
        }, inputProcRefCon: me)
        guard set(kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 1, heard, "input callback"),
              set(kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, silent, "render callback"),
              check(AudioUnitInitialize(unit), "initialize"),
              check(AudioOutputUnitStart(unit), "start") else { AudioComponentInstanceDispose(unit); return nil }
    }
    func stop() {
        AudioOutputUnitStop(unit); AudioUnitUninitialize(unit); AudioComponentInstanceDispose(unit)
    }
}

func say(_ device: String) {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/say")
    p.arguments = ["-v", "Samantha", "-a", device,
                   "Test number two. One, two, three, four, five. The quick brown fox jumps over the lazy dog."]
    do { try p.run(); p.waitUntilExit() } catch { print("  say: \(error)") }
    if p.terminationStatus != 0 { print("  say: exit code \(p.terminationStatus)") }
}
func pause(_ s: Double) { Thread.sleep(forTimeInterval: s) }

/// input: the candidate microphone; playInto: where the speech is played
func probe(_ label: String, input: String, playInto: String, output: String) {
    print("\n=== \(label): input '\(input)', say -> '\(playInto)', VPIO output '\(output)'")
    guard let i = find(input), let o = find(output) else { print("  device not found"); return }
    let before = Raw(i); pause(0.5); say(playInto); pause(0.5); before.stop()
    print("  raw without VPIO : \(before.meter.report())")
    for bypass in [false, true] {
        guard let v = VPIO(input: i, output: o, bypass: bypass) else { print("  VPIO did not open"); continue }
        pause(2.0)
        let during = Raw(i)
        pause(0.2); say(playInto); pause(0.7)
        during.stop(); v.stop()
        print("  VPIO \(bypass ? "bypass     " : "processed  "): \(v.meter.report())"
              + (v.errors > 0 ? " [render errors \(v.errors), \(v.lastError)]" : ""))
        print("  raw during VPIO : \(during.meter.report())")
        pause(1.0)
    }
}

setvbuf(stdout, nil, _IOLBF, 0)
var a = addr(kAudioHardwarePropertyDefaultOutputDevice), out = AudioObjectID(0), size = UInt32(4)
AudioObjectGetPropertyData(system, &a, 0, nil, &size, &out)
probe("BlackHole 2ch", input: "BlackHole 2ch", playInto: "BlackHole 2ch", output: string(out, kAudioObjectPropertyName))
print("\nDONE")
