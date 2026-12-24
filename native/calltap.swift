// CallTap: captures what other processes play (a CoreAudio process tap, macOS 14.2+) and streams it to a unix socket.
// It also reports which processes run audio and on which devices.
//
// The idea of hearing a Continuity call through a process tap and a private aggregate device comes from
// https://github.com/sivelswhy/callbot (Apache-2.0); this is a separate implementation.
//
// It is an app of its own (not a tool run by Terminal) so that macOS can ask for, and remember, the
// "System Audio Recording" permission. Without that permission a tap delivers zeros and no error.
//
// Usage: CallTap --socket PATH [--exclude PID,...] [--include NAME,...] [--meter]
// Messages: 1 byte kind, 4 bytes little-endian length, payload.
//   'H' JSON header, 'A' mono Float32 samples at header.rate, 'S' JSON status (every 0.5 s), 'E' error text

import CoreAudio
import Darwin
import Foundation

// MARK: arguments and socket

var socketPath = "", excluded: [pid_t] = [], included: [String] = [], metering = false
var args = Array(CommandLine.arguments.dropFirst())
while !args.isEmpty {
    switch args.removeFirst() {
    case "--socket": socketPath = args.removeFirst()
    case "--exclude": excluded = args.removeFirst().split(separator: ",").compactMap { pid_t($0) }
    case "--include": included = args.removeFirst().split(separator: ",").map { $0.lowercased() }
    case "--meter": metering = true
    default: break
    }
}

signal(SIGPIPE, SIG_IGN)
let fd = socket(AF_UNIX, SOCK_STREAM, 0)
var address = sockaddr_un()
address.sun_family = sa_family_t(AF_UNIX)
withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: socketPath.utf8.prefix($0.count - 1)) }
let connected = withUnsafePointer(to: &address) {
    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
}
guard connected == 0 else { exit(2) }

let sender = DispatchQueue(label: "send")
func send(_ kind: Character, _ payload: Data) {
    sender.async {
        var message = Data([kind.asciiValue!])
        var length = UInt32(payload.count).littleEndian
        withUnsafeBytes(of: &length) { message.append(contentsOf: $0) }
        message.append(payload)
        message.withUnsafeBytes { raw in
            var done = 0
            while done < raw.count {
                let n = write(fd, raw.baseAddress! + done, raw.count - done)
                if n <= 0 { exit(0) }          // the reader is gone
                done += n
            }
        }
    }
}
func sendJSON(_ kind: Character, _ object: Any) { send(kind, try! JSONSerialization.data(withJSONObject: object)) }

// MARK: CoreAudio properties

func addr(_ selector: AudioObjectPropertySelector,
          _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
}
func value<T>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ initial: T) -> T {
    var a = addr(selector), result = initial, size = UInt32(MemoryLayout<T>.size)
    let status = withUnsafeMutablePointer(to: &result) { AudioObjectGetPropertyData(object, &a, 0, nil, &size, $0) }
    return status == noErr ? result : initial
}
func list(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector,
          _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> [AudioObjectID] {
    var a = addr(selector, scope), size = UInt32(0)
    guard AudioObjectGetPropertyDataSize(object, &a, 0, nil, &size) == noErr, size > 0 else { return [] }
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / 4)
    guard AudioObjectGetPropertyData(object, &a, 0, nil, &size, &ids) == noErr else { return [] }
    return Array(ids.prefix(Int(size) / 4))
}
func string(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String {
    var a = addr(selector), size = UInt32(MemoryLayout<CFString?>.size)
    var result: Unmanaged<CFString>?
    guard AudioObjectGetPropertyData(object, &a, 0, nil, &size, &result) == noErr, let result else { return "" }
    return result.takeRetainedValue() as String
}
let system = AudioObjectID(kAudioObjectSystemObject)
func deviceName(_ id: AudioObjectID) -> String { id == 0 ? "" : string(id, kAudioObjectPropertyName) }

struct Process {
    let object: AudioObjectID, pid: pid_t, name: String, bundle: String
}
func processes() -> [Process] {
    list(system, kAudioHardwarePropertyProcessObjectList).map { object in
        let pid = value(object, kAudioProcessPropertyPID, pid_t(-1))
        var buffer = [CChar](repeating: 0, count: 256)
        proc_name(pid, &buffer, 255)
        return Process(object: object, pid: pid, name: String(cString: buffer), bundle: string(object, kAudioProcessPropertyBundleID))
    }
}

// MARK: tap

final class Tap {
    let rate: Double
    private var tap = AudioObjectID(kAudioObjectUnknown)
    private var aggregate = AudioObjectID(kAudioObjectUnknown)
    private var proc: AudioDeviceIOProcID?

    init?(_ description: CATapDescription, _ handler: @escaping ([Float]) -> Void) {
        description.uuid = UUID()
        description.muteBehavior = .unmuted
        description.isPrivate = true
        var status = AudioHardwareCreateProcessTap(description, &tap)
        guard status == noErr else { send("E", Data("process tap: OSStatus \(status)".utf8)); return nil }
        let format = value(tap, kAudioTapPropertyFormat, AudioStreamBasicDescription())
        rate = format.mSampleRate
        let output = value(system, kAudioHardwarePropertyDefaultOutputDevice, AudioObjectID(0))
        let outputUID = string(output, kAudioDevicePropertyDeviceUID)
        let settings: [String: Any] = [
            kAudioAggregateDeviceNameKey: "ownline tap",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceMainSubDeviceKey: outputUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outputUID]],
            kAudioAggregateDeviceTapListKey: [[kAudioSubTapDriftCompensationKey: true,
                                               kAudioSubTapUIDKey: description.uuid.uuidString]],
        ]
        status = AudioHardwareCreateAggregateDevice(settings as CFDictionary, &aggregate)
        guard status == noErr else { send("E", Data("aggregate device: OSStatus \(status)".utf8)); stop(); return nil }
        // The tap's streams come after those of the output device, which may have inputs of its own
        status = AudioDeviceCreateIOProcIDWithBlock(&proc, aggregate, nil) { _, input, _, _, _ in
            let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: input))
            guard let buffer = buffers.last, let data = buffer.mData else { return }
            let channels = Int(max(1, buffer.mNumberChannels))
            let frames = Int(buffer.mDataByteSize) / (4 * channels)
            let samples = data.assumingMemoryBound(to: Float.self)
            var mono = [Float](repeating: 0, count: frames)
            for i in 0..<frames {
                for c in 0..<channels { mono[i] += samples[i * channels + c] }
                mono[i] /= Float(channels)
            }
            handler(mono)
        }
        if status == noErr { status = AudioDeviceStart(aggregate, proc) }
        guard status == noErr else { send("E", Data("tap start: OSStatus \(status)".utf8)); stop(); return nil }
    }

    func stop() {
        if let proc {
            AudioDeviceStop(aggregate, proc)
            AudioDeviceDestroyIOProcID(aggregate, proc)
            self.proc = nil
        }
        if aggregate != 0 { AudioHardwareDestroyAggregateDevice(aggregate); aggregate = 0 }
        if tap != 0 { AudioHardwareDestroyProcessTap(tap); tap = 0 }
    }
}

// MARK: permission (the TCC calls are private API; without them the tap still works once allowed)

var allowed = "unknown"       // main thread only

/// Sets `allowed` at once, and again when the user answers the prompt; a tap made before that has to be made anew.
func askPermission() {
    typealias Preflight = @convention(c) (CFString, CFDictionary?) -> Int
    typealias Request = @convention(c) (CFString, CFDictionary?, @escaping (Bool) -> Void) -> Void
    guard let tcc = dlopen("/System/Library/PrivateFrameworks/TCC.framework/Versions/A/TCC", RTLD_NOW),
          let p = dlsym(tcc, "TCCAccessPreflight"), let r = dlsym(tcc, "TCCAccessRequest") else { return }
    let service = "kTCCServiceAudioCapture" as CFString
    switch unsafeBitCast(p, to: Preflight.self)(service, nil) {
    case 0: allowed = "granted"
    case 1: allowed = "denied"
    default:
        allowed = "not answered"
        unsafeBitCast(r, to: Request.self)(service, nil) { granted in
            DispatchQueue.main.async {
                allowed = granted ? "granted" : "denied"
                if granted { main?.stop(); main = nil }
            }
        }
    }
}

// MARK: main loop

var main: Tap?
var mainSet: [AudioObjectID] = []
var mainOutput = AudioObjectID(0)
var meters: [AudioObjectID: Tap] = [:]
let levels = NSLock()
var peaks: [AudioObjectID: (peak: Float, sum: Float, count: Int)] = [:]
var greeted = false
askPermission()

func tick() {
    let all = processes()
    let chosen = included.isEmpty
        ? all.filter { excluded.contains($0.pid) || $0.pid == getpid() }.map(\.object)
        : all.filter { p in included.contains { p.name.lowercased() == $0 || p.bundle.lowercased() == $0 } }.map(\.object)
    let output = value(system, kAudioHardwarePropertyDefaultOutputDevice, AudioObjectID(0))
    // While the prompt is open CoreAudio blocks on a tap, so none is made until it is answered
    let waiting = allowed == "not answered"
    if !waiting && (main == nil || chosen.sorted() != mainSet || output != mainOutput) {
        main?.stop()
        mainSet = chosen.sorted()
        mainOutput = output
        let description = included.isEmpty ? CATapDescription(stereoGlobalTapButExcludeProcesses: mainSet)
                                           : CATapDescription(stereoMixdownOfProcesses: mainSet)
        main = Tap(description) { mono in send("A", mono.withUnsafeBytes { Data($0) }) }
        if let main { sendJSON("H", ["rate": main.rate, "permission": allowed]) }
    }
    if waiting && !greeted { sendJSON("H", ["rate": 0, "permission": allowed]) }
    greeted = true
    if metering && !waiting {
        let playing = Set(all.filter { $0.pid != getpid() && value($0.object, kAudioProcessPropertyIsRunningOutput, UInt32(0)) != 0 }
            .map(\.object))
        for (object, tap) in meters where !playing.contains(object) { tap.stop(); meters[object] = nil }
        for object in playing where meters[object] == nil {
            meters[object] = Tap(CATapDescription(stereoMixdownOfProcesses: [object])) { mono in
                levels.lock(); defer { levels.unlock() }
                var l = peaks[object] ?? (0, 0, 0)
                for x in mono { l.peak = max(l.peak, abs(x)); l.sum += x * x }
                l.count += mono.count
                peaks[object] = l
            }
        }
    }
    levels.lock()
    let measured = peaks
    peaks = [:]
    levels.unlock()
    let running: [[String: Any]] = all.compactMap { p in
        let input = value(p.object, kAudioProcessPropertyIsRunningInput, UInt32(0)) != 0
        let out = value(p.object, kAudioProcessPropertyIsRunningOutput, UInt32(0)) != 0
        guard input || out else { return nil }
        var entry: [String: Any] = [
            "pid": Int(p.pid), "name": p.name, "bundle": p.bundle, "input": input, "output": out,
            "inputDevices": list(p.object, kAudioProcessPropertyDevices, kAudioObjectPropertyScopeInput).map(deviceName),
            "outputDevices": list(p.object, kAudioProcessPropertyDevices, kAudioObjectPropertyScopeOutput).map(deviceName),
        ]
        if let l = measured[p.object], l.count > 0 {
            entry["peak"] = Double(l.peak)
            entry["rms"] = Double((l.sum / Float(l.count)).squareRoot())
        }
        return entry
    }
    sendJSON("S", ["processes": running, "permission": allowed,
                   "defaultInput": deviceName(value(system, kAudioHardwarePropertyDefaultInputDevice, AudioObjectID(0))),
                   "defaultOutput": deviceName(output)])
}

let timer = DispatchSource.makeTimerSource(queue: .main)
timer.schedule(deadline: .now(), repeating: 0.5)
timer.setEventHandler(handler: tick)
timer.resume()

// Exit (and with it destroy the private taps) as soon as the reader closes the socket
DispatchQueue.global().async {
    var byte: UInt8 = 0
    while read(fd, &byte, 1) > 0 {}
    exit(0)
}
dispatchMain()
