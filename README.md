# Face liveness

The iPhone 16 rear camera and Safari display are the demo. The Windows laptop receives individual JPEG frames on the local network, detects and crops the largest face using OpenCV YuNet, then returns the fine-tuned MobileNetV3-Small score. Safari displays the first automatic **REAL** or **FAKE** decision. During the demo the server processes frames in memory and the laptop has no viewer or result display.

## 1. Install on the laptop

Use 64-bit Python 3.12 and Git for Windows. Run these commands from the project directory in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m liveness assets
```

The `assets` command downloads and verifies the YuNet face detector. [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).

## 2. Run the demo with the reviewer checkpoint

After installation, save the supplied `liveness-demo.pt` checkpoint as `weights/liveness-demo.pt`. It contains the trained classifier and its decision threshold. Reviewers can run inference immediately with the checkpoint and YuNet. The demo needs no training dataset or ImageNet download. The checkpoint was used for rehearsal, and its participant-held-out phone evaluation is pending.

Connect the iPhone and Windows laptop to the same private network. Find the laptop's Wi-Fi IPv4 address with `ipconfig`, then replace the example address below.

```powershell
$demoIp = '172.20.10.2'
& '.\.venv\Scripts\python.exe' -m liveness serve --host $demoIp --setup --checkpoint weights/liveness-demo.pt
```

Open the first printed link on the iPhone to install and fully trust the local demo certificate. Open the second link in Safari, tap **Start rear camera**, and grant camera access. Show the camera a face and wait for **REAL** or **FAKE**. Leave a clear gap between presentations. See the [iPhone setup steps](#4-rehearse-on-the-iphone) for certificate and network details.

## 3. Collect and prepare the phone dataset for training

CPU training works for a small class dataset. Use `--device auto` to train on a GPU when CUDA is available. Training downloads the [official TorchVision ImageNet-1K weights](https://docs.pytorch.org/vision/master/models/generated/torchvision.models.mobilenet_v3_small.html). For offline training, pass `--imagenet weights/mobilenet_v3_small-047dcff4.pth` after saving the [official weights file](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) there.

Get consent for recording, classroom analysis, and using each person's photo or short video to make that person's print and screen samples. Pick anonymous IDs and keep the files off public GitHub and personal cloud photo libraries. Delete the source media and derived crops after grades are released.

On the iPhone, use the rear main camera at 1×, ordinary Video mode, and ideally 1080p with `Settings → Camera → Formats → Most Compatible`. The four recorded presentations are:

| Folder | What the iPhone records |
| --- | --- |
| `real` | The consenting person directly in front of the camera |
| `print` | That person's photo printed on paper |
| `screen_photo` | A still photo of that person on another phone, tablet, or laptop |
| `video_replay` | A video of that person playing on another screen |

Start with one 4–6 second clip per condition per person, with their face already in view. A second take in another setting is better if there is time. Use multiple lights, distances, angles, prints and displays when available. Use similar room, framing and lighting across all four conditions so those traits do not become shortcuts. Keep a private note of lighting, medium, and distance for later failure analysis. [Apple's Windows import instructions](https://support.apple.com/en-us/120267).

Place the files in a private folder with the structure below. A JPEG is supported, but capture short clips for the closest match to the live demo.

```text
data/phone/
  p01/
    real/take01.MOV
    print/take01.MOV
    screen_photo/take01.MOV
    video_replay/take01.MOV
  p02/
    ...
```

If you already put numbered JPEGs or clips in `raw_data/`, keep those originals. A private CSV with `file,subject,kind,rotation` can import the confirmed labels using `python -m liveness import-captures --labels data/labels.csv`. The `file` column accepts the full filename or the number in a `photo_17_?jpg` name. Use optional clockwise rotation of 90, 180 or 270 for sideways photos. Select isolated, consented faces when possible. For group photos, leave ambiguous targets or unconfirmed people out of the split.

Use the same ID for a person's live and fake presentations. Aim for eight or more people. With eight fully recorded people, the default split is four train, two validation, and two test. At least three distinct people are required. You can specify `--split-file` with `{"train":["p01"],"validation":["p02"],"test":["p03"]}`, replacing those examples with **all** participants. Keep the test people fixed before comparing models.

### Public training supplement

The base download contains three examples per category. The local supplement also includes 12 additional [licensed Axon Labs genuine selfies](https://huggingface.co/datasets/AxonData/face-anti-spoofing-dataset). The sources are [Axon Labs' voluntary direct captures and screen-photo recaptures](https://huggingface.co/datasets/AxonData/Display_replay_attacks), [Axon Labs' print recaptures](https://huggingface.co/datasets/AxonData/print-attack-dataset), both CC BY 4.0, and the `toloka_video_fakes` files from [UniData's dataset](https://huggingface.co/datasets/ud-biometrics/2D-mask-attack-dataset), CC BY-NC-ND 4.0. Keep the UniData processing private and avoid redistributing its cropped footage. `data/supplement/provenance.json` records exact media sources, license URLs and checksums. The category describes what was presented to the capture camera. A video file can show a still photo on a screen, so the data labels come from the source methodology.

Add `--per-category 10 --extra-real 12 --extra-video 10` to recreate the publisher supplement used for the mirror rehearsal. The video examples come from [TrainingData's mobile liveness sample](https://huggingface.co/datasets/UniqueData/on-device-face-liveness-detection) and [UniData's genuine-only sample](https://huggingface.co/datasets/UniDataPro/face-anti-spoofing). Your own phone footage is the primary dataset for the graded run. Supplemental files only enter training and receive at most one quarter of the graded run's sampling weight inside a category.

```powershell
$python = '.\.venv\Scripts\python.exe'
# Run fetch-public only if the local supplement is missing.
& $python -m liveness fetch-public --per-category 10 --extra-real 12 --extra-video 10
& $python -m liveness prepare --supplement data/supplement
& $python -m liveness train --imagenet weights/mobilenet_v3_small-047dcff4.pth
& $python -m liveness evaluate
```

Omit `--imagenet` if you want TorchVision to download or load its cached ImageNet weights.

`prepare` reports the number of distinct participants, presentations and usable crops per condition and split. In `train`, the official ImageNet weights initialize MobileNetV3-Small, and a new two-logit linear layer is trained with the other weights frozen. The optional second phase also trains the last three feature blocks at a lower rate while keeping BatchNorm running statistics fixed. The best epoch uses balanced validation log loss. The REAL threshold is then chosen on validation presentations, with a default cost of two units for the fake acceptance rate and one for the real rejection rate. A false acceptance is costlier in the banking example because it can grant access to an impersonator. This is a classroom prototype.

`artifacts/run01/training.json` records the data summary, settings, best stage, calibration and validation results. `test.json` records the confusion matrix for scored presentations, fake acceptance and real rejection rates, no-decision counts, per-medium results, and candidate failures to inspect privately. Each row represents a presentation instead of treating frames from the same clip as independent. All-presentation accuracy counts missed detections as failures. Results from very small validation and test groups can move substantially with one additional presentation.

## 4. Rehearse on the iPhone

1. Turn on Personal Hotspot on the iPhone and connect the laptop to it over Wi-Fi. On Windows, run `ipconfig` and use the laptop's IPv4 address listed under Wi-Fi. The example IP below must be replaced. If Safari cannot reach that address on the iPhone-hosted hotspot, connect both devices to your own private router or a Windows mobile hotspot and repeat with the Windows IP on that network. [Apple?s Personal Hotspot instructions](https://support.apple.com/en-us/111785).
2. Run the setup command below. It prints two links and generates two QR images. Open the first one to download **CSAI-3210 Local Demo Root** within three minutes. Install it from Settings ? General ? VPN & Device Management, or use the **Profile Downloaded** shortcut. Under Settings ? General ? About ? Certificate Trust Settings, enable full trust for **CSAI-3210 Local Demo Root**. Keep the private keys in `.demo-tls` on your laptop. [Apple's certificate trust steps](https://support.apple.com/en-us/102390).
3. Open the second link in Safari, including its full text after `#`, or scan the phone QR. Allow access to the camera and local network if prompted. Cover the iPhone lens briefly to verify the feed and check that the preflight detects a face. If Windows asks about allowing Python to receive connections, use the private network you selected for the demo.

```powershell
$python = '.\.venv\Scripts\python.exe'
$demoIp = '172.20.10.2'  # Example only. Use the laptop's interface address.
& $python -m liveness serve --host $demoIp --setup --preflight
```

Use `--setup` on the first run or when switching laptop IP addresses. It can also be combined directly with `--collect data/phone` to begin recording without a separate preflight. Once the profile is trusted and the laptop address stays the same, omit `--setup` for restarts.

### Record missing examples from Safari

With the same network and certificate, stop preflight and start collection:

```powershell
& $python -m liveness serve --host $demoIp --collect data/phone
```

Open or scan the new HTTPS link. Start the rear camera, enter an anonymous person ID such as `p03`, choose the presentation label, confirm consent, and tap **Record 5 seconds**. Keep the face visible throughout the clip. The phone confirms the save and shows clip counts for that ID. Each saved clip is one timestamped sequence of JPEG frames, in one ZIP file. Use the same ID for that person's live face, printed photo, still photo on a screen, and playing video. Stop the collection server when finished. Normal demo mode hides the form and accepts no recording uploads.

If an upload is interrupted, keep Safari open and tap **Retry save**. If Safari cannot record or the laptop cannot decode a recording, use the built-in Camera app and the Windows USB import method above.

For the graded demo, stop preflight and start the following command. Open the newly printed URL on the iPhone and tap **Start rear camera** before the first trial. Restarting the server changes the link. Keep Safari in the foreground.

```powershell
& $python -m liveness serve --host $demoIp --checkpoint artifacts/run01/checkpoint.pt
```

For the mirror rehearsal, serve `artifacts/rehearsal-mirror-stable/checkpoint.pt` with the same command. It was trained with nine visually reviewed [mirror photos from Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Self-portrait_photographs_with_mirror) and three iPhone takes. Five mirror photos were reserved for comparison. The four existing phone clips informed the rehearsal cutoff. Source pages, authors and checksums are recorded in `data/rehearsal-sup-fit/mirror-provenance.json` and `data/rehearsal-sup-check/mirror-provenance.json`. Use a participant-held-out mobile evaluation for graded accuracy.

Safari uses the median of up to seven scored frames in a 1.8-second window.

`rehearse-public --context-crop` trains a rehearsal model on a square crop 1.8 times the larger dimension of the detected face. The default is 1.2 times that dimension. The checkpoint carries the crop size so phone inference and rehearsal calibration use the same framing.

Only the iPhone displays the answer. Safari holds the first decision for the current presentation. Let the camera see a clear gap between trials so the first answer can reset automatically. Before class, time several trials of all four conditions from when the presented face is in view to when the label first appears on the iPhone. If the network changes, rerun `tls --host` in the same `.demo-tls` folder to issue a leaf for the new IP. At the end of the assignment, remove the temporary trust profile from the iPhone.

## Rear-camera depth experiment

Apple documents disparity from the rear wide and ultrawide cameras through AVFoundation's `.builtInDualWideCamera`. The [optional Swift probe](DepthProbe/README.md) needs macOS, Xcode, and the actual iPhone 16 to verify supported depth formats and delivered data. The graded Safari classifier uses rear RGB. See [Apple's dual-wide camera documentation](https://developer.apple.com/documentation/avfoundation/avcapturedevice/devicetype-swift.struct/builtindualwidecamera) and [depth output documentation](https://developer.apple.com/documentation/avfoundation/avcapturedepthdataoutput).

## Submission checklist

The four-page PDF needs your name, student ID, and GitHub URL, the consented capture method and split counts, pretrained weights and layers trained, training settings, held-out matrix and error rates, threshold rationale, two or three observed failures with your explanations, an ethics discussion, and disclosure of AI coding assistance. Use the actual `training.json` and `test.json` files. Explain effects of lighting, devices, face size, and missed detection only where supported by the recordings. Share code and this README through GitHub and keep raw recordings, crops, derived results with subject IDs, TLS credentials, and course-only weights private.


The PDF generator fills the counts and metrics from the matching JSON files. Copy the example to `report-details.json`, fill in your own information and observations, then run:

```powershell
Copy-Item report-details.example.json report-details.json
& $python -m pip install reportlab
& $python -m liveness report
```

The generator writes `artifacts/CSAI-3210_Assignment2.pdf` and checks the four-page limit. Review the PDF before submitting to Canvas.
