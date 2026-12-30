// callui: the call's on-screen controls through the Accessibility API, and which call processes run audio.
// Needs Accessibility permission for the app that starts it (the terminal, or whatever runs `ownline`).
//
// Usage: callui state                        JSON: call windows (texts, button labels) and call audio
//        callui press LABEL [--require TEXT] [--beside OTHER]
//                                             press the one button LABEL of a call window (that shows TEXT, and has a
//                                             button OTHER too: Accept is pressed only next to Decline)
//        callui read-card [PNG]               what the picture of the incoming call card shows (of the card on screen, or
//                                             of an image file). Needs Screen Recording permission for the screen
//        callui click-card --require CALLER   read the card again and, if it is still CALLER's, click its green button
//        callui ask-screen                    ask macOS for the Screen Recording permission (may open its dialog)
//        callui quit-facetime                 ask the FaceTime app to quit (never a daemon, never a force kill)
//        callui close-window MARK             close the Terminal window whose title contains MARK

import Cocoa
import CoreAudio
import Darwin
import ScreenCaptureKit
import Vision

func attr(_ e: AXUIElement, _ name: String) -> CFTypeRef? {
    var v: CFTypeRef?
    AXUIElementCopyAttributeValue(e, name as CFString, &v)
    return v
}
func text(_ e: AXUIElement, _ name: String) -> String {
    // Phone numbers come wrapped in invisible direction marks
    String(String.UnicodeScalarView((attr(e, name) as? String ?? "").unicodeScalars.filter { $0.properties.generalCategory != .format }))
}
func frame(_ e: AXUIElement) -> CGRect? {
    guard let position = attr(e, "AXPosition"), let extent = attr(e, "AXSize") else { return nil }
    var origin = CGPoint.zero, size = CGSize.zero
    guard AXValueGetValue(position as! AXValue, .cgPoint, &origin), AXValueGetValue(extent as! AXValue, .cgSize, &size),
          size.width > 0, size.height > 0 else { return nil }
    return CGRect(origin: origin, size: size)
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
    var card: CGRect?       // of a card in Notification Center: global points, the origin at the top left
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
/// The "Click to Call" card and the banner of a call that is on were seen here on macOS 15.7. The banner of an INCOMING
/// call is such a card too, but an empty one: no buttons, no texts. That one is read from its picture, see `readCard`.
func callWindows() -> [Window] {
    var found: [Window] = []
    func cards(_ e: AXUIElement, _ app: String, _ depth: Int) {
        if depth > 12 { return }
        if text(e, "AXDescription") == "FACETIME_NOTIFICATION" {
            var window = Window(app: app, card: frame(e))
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

// The incoming call card, which Accessibility shows as an empty element: read from its picture.

struct Failure: Error { let message: String }

struct Card {
    let caller: String, kind: String        // the two lines of text: who calls, and "from your iPhone"
    let accept: CGRect, decline: CGRect     // the green and the red button, in pixels of the picture
}

/// The bounding boxes of the button-sized areas of one colour. All sizes are relative to the card.
func blobs(_ pixels: [UInt8], _ width: Int, _ height: Int, _ matches: (Int, Int, Int) -> Bool) -> [CGRect] {
    var mask = (0..<width * height).map { matches(Int(pixels[$0 * 4]), Int(pixels[$0 * 4 + 1]), Int(pixels[$0 * 4 + 2])) }
    var found: [CGRect] = []
    for start in mask.indices where mask[start] {
        var (left, right, top, bottom, count) = (width, 0, height, 0, 0)
        var stack = [start]
        mask[start] = false
        while let i = stack.popLast() {
            let x = i % width, y = i / width
            (left, right, top, bottom, count) = (min(left, x), max(right, x), min(top, y), max(bottom, y), count + 1)
            for (near, inside) in [(i - 1, x > 0), (i + 1, x < width - 1), (i - width, y > 0), (i + width, y < height - 1)]
            where inside && mask[near] {
                mask[near] = false
                stack.append(near)
            }
        }
        let box = CGRect(x: left, y: top, width: right - left + 1, height: bottom - top + 1)
        let w = box.width / CGFloat(width), h = box.height / CGFloat(height)
        // Filled but for the white handset and the round corners
        if w > 0.05 && w < 0.4 && h > 0.12 && h < 0.5 && CGFloat(count) > 0.6 * box.width * box.height { found.append(box) }
    }
    return found
}

/// Accept and Decline: the one green area with a red one of about the same size right below it.
func buttons(_ image: CGImage) throws -> (accept: CGRect, decline: CGRect) {
    let width = image.width, height = image.height
    var pixels = [UInt8](repeating: 0, count: width * height * 4)
    let drawn = pixels.withUnsafeMutableBytes { buffer -> Bool in
        guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return true
    }
    guard drawn else { throw Failure(message: "cannot read the pixels of the card") }
    let green = blobs(pixels, width, height) { r, g, b in g > 150 && g - r > 80 && g - b > 60 }
    let red = blobs(pixels, width, height) { r, g, b in r > 180 && r - g > 100 && r - b > 100 }
    let pairs = green.flatMap { g in red.filter { r in
        abs(r.midX - g.midX) < g.width * 0.25 && r.minY >= g.maxY && r.minY - g.maxY < g.height
            && abs(r.width - g.width) < g.width * 0.3 && abs(r.height - g.height) < g.height * 0.3
    }.map { (accept: g, decline: $0) } }
    guard pairs.count == 1 else {
        throw Failure(message: "\(pairs.count) pairs of a green button above a red one (green: \(green.count), red: \(red.count))")
    }
    return pairs[0]
}

func lines(_ image: CGImage) throws -> [(text: String, box: CGRect)] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US", "ru-RU"]
    request.usesLanguageCorrection = false      // it would "correct" names and numbers
    do { try VNImageRequestHandler(cgImage: image).perform([request]) } catch {
        throw Failure(message: "text recognition: \(error.localizedDescription)")
    }
    return (request.results ?? []).compactMap { line in
        guard let text = line.topCandidates(1).first?.string else { return nil }
        let b = line.boundingBox        // 0...1, the origin at the bottom left
        return (text, CGRect(x: b.minX, y: 1 - b.maxY, width: b.width, height: b.height))
    }
}

/// Throws unless the picture is, beyond doubt, the card of an incoming iPhone call.
func readCard(_ image: CGImage) throws -> Card {
    let (accept, decline) = try buttons(image)
    let read = try lines(image)
    func says(_ text: String, _ word: String) -> Bool { text.lowercased().filter { !$0.isWhitespace }.contains(word) }
    // Accepting a FaceTime video call would turn the camera on
    guard !read.contains(where: { says($0.text, "facetime") }) else { throw Failure(message: "a FaceTime call, not an iPhone call") }
    // Only text beside the buttons: the rectangle has a margin with the desktop in it
    let beside = read.filter { $0.box.maxX * CGFloat(image.width) <= accept.minX }
    guard let kind = beside.filter({ says($0.text, "iphone") }).max(by: { $0.box.minY < $1.box.minY }) else {
        throw Failure(message: "the card does not say 'iPhone'")
    }
    let above = beside.filter { $0.box.midY < kind.box.minY && abs($0.box.minX - kind.box.minX) < 0.05 }
    guard let caller = above.max(by: { $0.box.minY < $1.box.minY }) else { throw Failure(message: "no caller on the card") }
    return Card(caller: caller.text, kind: kind.text, accept: accept, decline: decline)
}

func cardOnScreen() throws -> CGRect {
    let cards = callWindows().filter { $0.app == "com.apple.notificationcenterui" }
    guard cards.count == 1, cards[0].buttons.isEmpty, let rect = cards[0].card else {
        throw Failure(message: "no single call card without buttons on screen (\(cards.count) cards)")
    }
    return onDisplay(rect)
}

/// The card may stick out of the screen by a point (seen: 1543 + 378 on a 1920 wide screen). Cut to the display that
/// holds nearly all of it, so that the capture and the click share one rectangle. Otherwise unchanged: capture refuses.
func onDisplay(_ rect: CGRect) -> CGRect {
    var ids = [CGDirectDisplayID](repeating: 0, count: 16)
    var count: UInt32 = 0
    CGGetActiveDisplayList(16, &ids, &count)
    for id in ids.prefix(Int(count)) {
        let part = rect.intersection(CGDisplayBounds(id))
        if !part.isNull, part.width * part.height >= 0.95 * rect.width * rect.height { return part }
    }
    return rect
}

/// The picture of `rect` of the screen, as it looks: with whatever covers the card, as a click would hit that.
func capture(_ rect: CGRect) throws -> CGImage {
    guard CGPreflightScreenCaptureAccess() else { throw Failure(message: "no Screen Recording access") }
    _ = NSApplication.shared        // ScreenCaptureKit needs the connection to the window server
    var result: Result<CGImage, Error> = .failure(Failure(message: "no answer from ScreenCaptureKit"))
    let done = DispatchSemaphore(value: 0)
    SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true) { content, error in
        guard let display = content?.displays.first(where: { $0.frame.contains(rect) }) else {
            result = .failure(error ?? Failure(message: "the card is not inside one display"))
            done.signal()
            return
        }
        let filter = SCContentFilter(display: display, excludingWindows: [])
        let settings = SCStreamConfiguration()
        settings.sourceRect = rect.offsetBy(dx: -display.frame.minX, dy: -display.frame.minY)
        settings.width = Int(rect.width * CGFloat(filter.pointPixelScale))
        settings.height = Int(rect.height * CGFloat(filter.pointPixelScale))
        settings.showsCursor = false
        SCScreenshotManager.captureImage(contentFilter: filter, configuration: settings) { image, error in
            result = image.map { .success($0) } ?? .failure(error ?? Failure(message: "no picture"))
            done.signal()
        }
    }
    guard done.wait(timeout: .now() + 5) == .success else { throw Failure(message: "the screen capture took too long") }
    do { return try result.get() } catch let failure as Failure { throw failure } catch {
        throw Failure(message: "screen capture: \(error.localizedDescription)")
    }
}

func describe(_ card: Card, _ image: CGImage) -> [String: Any] {
    func box(_ r: CGRect) -> [Int] { [r.minX, r.minY, r.width, r.height].map { Int($0) } }
    return ["ok": true, "caller": card.caller, "kind": card.kind, "image": [image.width, image.height],
            "accept": box(card.accept), "decline": box(card.decline)]
}

/// Click and put the pointer back where it was.
func click(_ point: CGPoint) throws {
    let source = CGEventSource(stateID: .hidSystemState)
    guard let before = CGEvent(source: nil)?.location else { throw Failure(message: "cannot read the mouse position") }
    let events = [CGEventType.mouseMoved, .leftMouseDown, .leftMouseUp].compactMap {
        CGEvent(mouseEventSource: source, mouseType: $0, mouseCursorPosition: point, mouseButton: .left)
    }
    guard events.count == 3 else { throw Failure(message: "cannot create the mouse events") }
    for event in events {
        event.flags = []        // a held Control would make it a right click
        event.post(tap: .cghidEventTap)
        usleep(60_000)
    }
    CGWarpMouseCursorPosition(before)
    CGAssociateMouseAndMouseCursorPosition(1)       // no pause of the real mouse after the warp
}

func clickCard(of caller: String) throws {
    func same(_ a: String, _ b: String) -> Bool {
        let (a, b) = (a.lowercased().filter { $0.isLetter || $0.isNumber }, b.lowercased().filter { $0.isLetter || $0.isNumber })
        return !a.isEmpty && a == b
    }
    let rect = try cardOnScreen()
    let image = try capture(rect)
    let card = try readCard(image)
    guard same(card.caller, caller) else { throw Failure(message: "the card shows another caller now") }
    // Reading the text takes a while: the buttons must still be there, and at rest
    let again = try buttons(try capture(rect))
    guard again.accept == card.accept, again.decline == card.decline, try cardOnScreen() == rect else {
        throw Failure(message: "the card moved")
    }
    try click(CGPoint(x: rect.minX + card.accept.midX * rect.width / CGFloat(image.width),
                      y: rect.minY + card.accept.midY * rect.height / CGFloat(image.height)))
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
    emit(["trusted": AXIsProcessTrusted(), "screen_recording": CGPreflightScreenCaptureAccess(), "audio": callAudio(),
          "windows": callWindows().map { window in
              var shown: [String: Any] = ["app": window.app, "texts": window.texts, "buttons": window.buttons.map(\.label)]
              if let r = window.card { shown["card"] = [r.minX, r.minY, r.width, r.height].map { Int($0) } }
              return shown
          }])
case "read-card" where args.count <= 2:
    do {
        let image: CGImage
        if args.count == 2 {
            guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[1]) as CFURL, nil),
                  let loaded = CGImageSourceCreateImageAtIndex(source, 0, nil) else { fail("cannot read \(args[1])") }
            image = loaded
        } else {
            image = try capture(try cardOnScreen())
        }
        emit(describe(try readCard(image), image))
    } catch { fail((error as? Failure)?.message ?? "\(error)") }
case "click-card" where args.count == 3 && args[1] == "--require":
    do { try clickCard(of: args[2]) } catch {
        // Every failure comes before the first mouse event
        emit(["ok": false, "clicked": false, "error": (error as? Failure)?.message ?? "\(error)"])
        exit(1)
    }
    emit(["ok": true, "clicked": true])
case "ask-screen":
    emit(["ok": CGRequestScreenCaptureAccess()])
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
    fail("usage: callui state | press LABEL [--require TEXT] [--beside OTHER] | read-card [PNG] | click-card --require CALLER | ask-screen | quit-facetime | close-window MARK")
}
