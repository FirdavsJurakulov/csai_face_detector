import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import SwiftUI
import UIKit

// Open on a real iPhone, with NSCameraUsageDescription set in the app target.
struct ContentView: View {
    @StateObject private var probe = DepthProbe()

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("Rear camera depth").font(.title.bold())
            CameraPreview(session: probe.session)
                .frame(minHeight: 320)
                .clipShape(RoundedRectangle(cornerRadius: 20))
            Text(probe.status).font(.body.monospacedDigit())
            Spacer(minLength: 0)
        }
        .padding()
        .onAppear { probe.start() }
        .onDisappear { probe.stop() }
    }
}

private struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.preview.session = session
        view.preview.videoGravity = .resizeAspect
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}

private final class PreviewView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}

private final class DepthProbe: NSObject, ObservableObject, AVCaptureDataOutputSynchronizerDelegate {
    let session = AVCaptureSession()
    @Published private(set) var status = "Checking camera permission…"

    private let queue = DispatchQueue(label: "local.csai3210.depth")
    private let video = AVCaptureVideoDataOutput()
    private let depth = AVCaptureDepthDataOutput()
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private var frames = 0

    func start() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            queue.async { self.configureAndRun() }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { allowed in
                if allowed {
                    self.queue.async { self.configureAndRun() }
                } else {
                    self.report("Allow camera access in Settings.")
                }
            }
        default:
            report("Allow camera access in Settings.")
        }
    }

    func stop() {
        queue.async {
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    private func report(_ message: String) {
        DispatchQueue.main.async { self.status = message }
    }

    private func configureAndRun() {
        if session.isRunning { return }
        if synchronizer != nil {
            session.startRunning()
            return
        }
        guard let rear = AVCaptureDevice.default(.builtInDualWideCamera, for: .video, position: .back) else {
            report("This device did not expose a rear dual-wide camera.")
            return
        }
        let formats = rear.formats.filter { format in
            let width = CMVideoFormatDescriptionGetDimensions(format.formatDescription).width
            return (640...1920).contains(width) && !format.supportedDepthDataFormats.isEmpty
        }
        guard let format = formats.last ?? rear.formats.first(where: { !$0.supportedDepthDataFormats.isEmpty }),
              let depthFormat = format.supportedDepthDataFormats.first else {
            report("The dual-wide camera exposed no depth or disparity format.")
            return
        }

        session.beginConfiguration()
        do {
            session.sessionPreset = .inputPriority
            let input = try AVCaptureDeviceInput(device: rear)
            guard session.canAddInput(input) else {
                throw ProbeError.available("Could not add the rear dual-wide camera.")
            }
            session.addInput(input)
            try rear.lockForConfiguration()
            rear.activeFormat = format
            rear.activeDepthDataFormat = depthFormat
            rear.unlockForConfiguration()
            guard session.canAddOutput(video) else {
                throw ProbeError.available("Could not add the rear RGB output.")
            }
            session.addOutput(video)
            guard session.canAddOutput(depth) else {
                throw ProbeError.available("This rear format did not allow streaming depth alongside RGB.")
            }
            depth.isFilteringEnabled = false
            session.addOutput(depth)
            let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [video, depth])
            sync.setDelegate(self, queue: queue)
            synchronizer = sync
            session.commitConfiguration()
        } catch {
            session.outputs.forEach(session.removeOutput)
            session.inputs.forEach(session.removeInput)
            session.commitConfiguration()
            if let probeError = error as? ProbeError, case let .available(message) = probeError {
                report(message)
            } else {
                report("Rear depth setup failed: \(error.localizedDescription)")
            }
            return
        }
        let lenses = rear.constituentDevices.count
        report("Rear dual-wide camera active (\(lenses) lenses). Waiting for synchronized depth.")
        session.startRunning()
    }

    func dataOutputSynchronizer(
        _ synchronizer: AVCaptureDataOutputSynchronizer,
        didOutput outputs: AVCaptureSynchronizedDataCollection
    ) {
        guard let rgb = outputs.synchronizedData(for: video) as? AVCaptureSynchronizedSampleBufferData,
              let depthSample = outputs.synchronizedData(for: depth) as? AVCaptureSynchronizedDepthData,
              !rgb.sampleBufferWasDropped, !depthSample.depthDataWasDropped else { return }
        frames += 1
        if frames != 1 && !frames.isMultiple(of: 5) { return }

        let data = depthSample.depthData
        let disparity = data.depthDataType == kCVPixelFormatType_DisparityFloat16
            || data.depthDataType == kCVPixelFormatType_DisparityFloat32
        let pixelType = disparity ? kCVPixelFormatType_DisparityFloat32 : kCVPixelFormatType_DepthFloat32
        let map = data.converting(toDepthDataType: pixelType).depthDataMap
        guard CVPixelBufferLockBaseAddress(map, .readOnly) == kCVReturnSuccess else { return }
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return }

        let width = CVPixelBufferGetWidth(map)
        let height = CVPixelBufferGetHeight(map)
        let stride = CVPixelBufferGetBytesPerRow(map)
        var center = [Float]()
        var sampled = 0
        for rowIndex in (height / 3)..<(2 * height / 3) {
            let row = base.advanced(by: rowIndex * stride).assumingMemoryBound(to: Float.self)
            for column in (width / 3)..<(2 * width / 3) {
                sampled += 1
                if row[column].isFinite && row[column] > 0 { center.append(row[column]) }
            }
        }
        center.sort()
        let valid = sampled > 0 ? 100 * center.count / sampled : 0
        let kind = disparity ? "disparity" : "depth"
        let middle = center.isEmpty ? "unavailable" : String(format: "%.3f", center[center.count / 2])
        report("Synchronized pairs: \(frames)\n\(width) × \(height) \(kind) map\nCenter median: \(middle) · \(valid)% valid")
    }

    private enum ProbeError: Error {
        case available(String)
    }
}
