# Rear depth probe

Open Xcode on a Mac, create an iOS App with the SwiftUI interface, and set its deployment target to iOS 16 or later and Swift Language Version to Swift 5. Replace the generated `ContentView.swift` with this folder's file. In the target's **Info**, add **Privacy – Camera Usage Description** with a reason such as “Read the rear cameras and report synchronized depth for the class project.” Select your development team and run the app on the physical iPhone 16.

The probe opens the rear `.builtInDualWideCamera` device, selects a video format with a supported depth format, and attempts to synchronize the RGB output and depth/disparity output. Move a non-face object toward and away from the middle of the preview for a first check. A rising paired-frame count and changing center readings show depth or disparity is arriving on that configuration. The map type and valid coverage are displayed. The experiment neither stores media nor contributes to the demo verdict.

Try a flat reference and a non-flat reference with similar framing. Compare repeated captures before making any claim about whether the sensor distinguishes real faces from the lesson's print or display samples. The included source has not been built or run on Apple hardware here.
