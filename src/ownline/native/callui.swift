// callui: the call's on-screen controls through the Accessibility API, and which call processes run audio.
// Needs Accessibility permission for the app that starts it (the terminal, or whatever runs `ownline`).
//
// Usage: callui state                        JSON: call windows (texts, button labels) and call audio
//        callui press LABEL [--require TEXT] [--beside OTHER]
//                                             press the one button LABEL of a call window (that shows TEXT, and has a
//                                             button OTHER too: Accept is pressed only next to Decline)
//        callui quit-facetime                 ask the FaceTime app to quit (never a daemon, never a force kill)
//        callui close-window MARK             close the Terminal window whose title contains MARK

import Cocoa
import CoreAudio
import Darwin

func attr(_ e: AXUIElement, _ name: String) -> CFTypeRef? {
    var v: CFTypeRef?
    AXUIElementCopyAttributeValue(e, name as CFString, &v)
    return v
}
func text(_ e: AXUIElement, _ name: String) -> String {
    // Phone numbers come wrapped in invisible direction marks
    String(String.UnicodeScalarView((attr(e, name) as? String ?? "").unicodeScalars.filter { $0.properties.generalCategory != .format }))
}
func children(_ e: AXUIElement) -> [AXUIElement] { attr(e, "AXChildren") as? [AXUIElement] ?? [] }
func apps(_ bundle: (String) -> Bool) -> [(String, AXUIElement)] {
    NSWorkspace.shared.runningApplications.compactMap { app in
        guard let id = app.bundleIdentifier, bundle(id) else { return nil }
        let element = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetMessagingTimeout(element, 2)
        return (id, element)
    }
}

struct Window {
    let app: String
    var texts: [String] = []
    var buttons: [(label: String, element: AXUIElement)] = []
}

func read(_ e: AXUIElement, into window: inout Window, depth: Int = 0) {
    if depth > 15 { return }
    let labels = ["AXDescription", "AXTitle", "AXValue"].map { text(e, $0) }.filter { !$0.isEmpty }
    if text(e, "AXRole") == "AXButton" {
        if let label = labels.first { window.buttons.append((label, e)) }
    } else {
        window.texts += labels
    }
    for c in children(e) { read(c, into: &window, depth: depth + 1) }
}

/// FaceTime's cards in Notification Center (other apps' notifications are never read), and the call apps' windows.
/// The "Click to Call" card and the banner of a call that is on were seen here on macOS 15.7. NOT VERIFIED: that the
/// banner of an INCOMING call is such a card too, and that its Accept and Decline are plain AXButtons.
func callWindows() -> [Window] {
    var found: [Window] = []
    func cards(_ e: AXUIElement, _ app: String, _ depth: Int) {
        if depth > 12 { return }
        if text(e, "AXDescription") == "FACETIME_NOTIFICATION" {
            var window = Window(app: app)
            for c in children(e) { read(c, into: &window) }
            found.append(window)
            return
        }
        for c in children(e) { cards(c, app, depth + 1) }
    }
    for (id, app) in apps({ $0 == "com.apple.notificationcenterui" }) {
        for w in attr(app, "AXWindows") as? [AXUIElement] ?? [] { cards(w, id, 0) }
    }
    for (id, app) in apps({ $0.lowercased().hasPrefix("com.apple.facetime") || $0 == "com.apple.mobilephone" }) {
        for w in attr(app, "AXWindows") as? [AXUIElement] ?? [] {
            var window = Window(app: id)
            read(w, into: &window)
            found.append(window)
        }
    }
    return found
}

func callAudio() -> [[String: Any]] {
    func address(_ s: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: s, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    }
    func number(_ object: AudioObjectID, _ s: AudioObjectPropertySelector) -> UInt32 {
        var a = address(s), result = UInt32(0), size = UInt32(4)
        return AudioObjectGetPropertyData(object, &a, 0, nil, &size, &result) == noErr ? result : 0
    }
    var a = address(kAudioHardwarePropertyProcessObjectList), size = UInt32(0)
    let system = AudioObjectID(kAudioObjectSystemObject)
    guard AudioObjectGetPropertyDataSize(system, &a, 0, nil, &size) == noErr else { return [] }
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / 4)
    guard AudioObjectGetPropertyData(system, &a, 0, nil, &size, &ids) == noErr else { return [] }
    return ids.compactMap { object in
        var name = [CChar](repeating: 0, count: 256)
        proc_name(pid_t(bitPattern: number(object, kAudioProcessPropertyPID)), &name, 255)
        let input = number(object, kAudioProcessPropertyIsRunningInput) != 0
        let output = number(object, kAudioProcessPropertyIsRunningOutput) != 0
        return input || output ? ["name": String(cString: name), "input": input, "output": output] : nil
    }
}

func emit(_ object: [String: Any]) {
    print(String(data: try! JSONSerialization.data(withJSONObject: object), encoding: .utf8)!)
}
func fail(_ message: String) -> Never {
    emit(["ok": false, "error": message])
    exit(1)
}

let args = Array(CommandLine.arguments.dropFirst())
switch args.first {
case "state":
    emit(["trusted": AXIsProcessTrusted(), "audio": callAudio(),
          "windows": callWindows().map { ["app": $0.app, "texts": $0.texts, "buttons": $0.buttons.map(\.label)] as [String: Any] }])
case "press" where args.count >= 2:
    var require = "", beside = ""
    var rest = args.dropFirst(2)
    while let option = rest.popFirst() {
        // An option that is not understood must not widen what gets pressed
        guard let value = rest.popFirst(), !value.isEmpty else { fail("\(option) needs a value") }
        switch option {
        case "--require": require = value
        case "--beside": beside = value
        default: fail("unknown option \(option)")
        }
    }
    let matches = callWindows().filter { require.isEmpty || $0.texts.contains(require) }
        .filter { beside.isEmpty || $0.buttons.contains { $0.label == beside } }
        .flatMap { $0.buttons.filter { $0.label == args[1] }.map(\.element) }
    guard matches.count == 1 else { fail("\(matches.count) buttons match") }
    let status = AXUIElementPerformAction(matches[0], "AXPress" as CFString)
    guard status == .success else { fail("AXPress: \(status.rawValue)") }
    emit(["ok": true])
case "quit-facetime":
    let running = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.FaceTime")
    emit(["ok": !running.isEmpty && running.allSatisfy { $0.terminate() }])
case "close-window" where args.count == 2:
    var closed = 0
    for (_, app) in apps({ $0 == "com.apple.Terminal" }) {
        for w in attr(app, "AXWindows") as? [AXUIElement] ?? [] where text(w, "AXTitle").contains(args[1]) {
            if let button = attr(w, "AXCloseButton"),
               AXUIElementPerformAction(button as! AXUIElement, "AXPress" as CFString) == .success { closed += 1 }
        }
    }
    emit(["ok": closed > 0])
default:
    fail("usage: callui state | press LABEL [--require TEXT] [--beside OTHER] | quit-facetime | close-window MARK")
}
