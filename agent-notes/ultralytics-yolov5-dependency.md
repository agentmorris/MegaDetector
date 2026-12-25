# Replacing the ultralytics-yolov5 dependency

This is a seed prompt for a future agent session. It was written on 2026-12-25, after debugging CI failures on [PR 289](https://github.com/agentmorris/MegaDetector/pull/289). Related TODO items: `remove-ultralytics-yolov5-build-dependency` and `pkg-resources-deprecation`. Re-check versions and URLs before relying on them.

## Summary

MegaDetector depends on `ultralytics-yolov5 == 0.1.1`, a frozen 2022 snapshot of YOLOv5. Installing it requires a successful download from GitHub, so installs fail when GitHub has a bad moment. It also imports `pkg_resources`, which forces MegaDetector to pin `setuptools<82`.

Recommendation: publish our own copy of the package, built from the PyPI source archive (not from the existing GitHub snapshot), and depend on that. Fixing `pkg_resources` in the same copy is easy, and a tested patch is below. Two things need a decision first: licensing, and a conflict with the `yolov5` package that SpeciesNet uses.

## Why this package breaks installs

Three things combine:

- Version 0.1.1 is only published on PyPI as a source archive (`.tar.gz`), with no wheel, so pip has to run its `setup.py` on every fresh install.
- `setup.py` downloads the README at build time, just to fill in the package description: `README = request.urlopen('https://raw.githubusercontent.com/ultralytics/yolov5/master/README.md').read().decode('utf-8')`.
- There is no retry or fallback, so any HTTP error fails the build, and pip then installs none of MegaDetector's dependencies.

In the PR 289 runs, the error was `HTTP Error 503: Backend.max_conn reached`. The TODO item mentions 403 errors; those did not show up in the logs checked for this note, but the mechanism would be the same.

This affects users as well as CI: `pip install megadetector` fails the same way. It usually doesn't show up on development machines, because the package is already installed (or pip has cached a wheel it built earlier).

Two workflow details made the CI failures confusing. `pip install -e . || echo "No pyproject.toml found"` hid the failure on Linux and Mac, so pytest ran without any dependencies and reported `ModuleNotFoundError` for numpy, torch, etc. The default `fail-fast` setting also cancelled every other job after one failure. Both were changed at the same time this note was written, and the install step now retries up to 5 times. That makes CI more tolerant, but does nothing for users.

## Recommended approach

### 1. Start from the PyPI source archive

Use the contents of `ultralytics-yolov5-0.1.1.tar.gz` from PyPI. Do not start from [agentmorris/ultralytics-yolov5](https://github.com/agentmorris/ultralytics-yolov5), even though the TODO item suggests it. That repo is a snapshot of a later state of AyushExel/yolov5 (it includes commits from January 2023; 0.1.1 was published in June 2022). It has no `setup.py` and no `yolov5/` package folder, and its code differs from what users run today. Starting from the PyPI archive means the only behavior changes are the ones we make.

### 2. Keep the import name

The PyPI name can change (the TODO item suggests `md-ultralytics-yolov5`, which was unused on PyPI when this was written), but the importable package should still be called `yolov5`:

- `pytorch_detector.py` imports from `yolov5.utils.general` and `yolov5.utils.augmentations`.
- The MDv5 weights are pickles that refer to `models.yolo` and `models.common`. Those resolve because `yolov5/models/yolo.py` appends the package folder to `sys.path`. Parts of the package also use `from utils...` and `from models...` imports that rely on this. Don't tidy up those imports or the `sys.path` code.
- `_clean_yolo_imports()` in `pytorch_detector.py` looks for "yolov5" in module paths.

### 3. Fix the build and pkg_resources

`pkg_resources` is used in two files, `utils/general.py` and `utils/loggers/__init__.py`. Both are always loaded, because `yolov5/__init__.py` imports the training code. The `packaging` library and `importlib.metadata` cover everything it is used for:

```diff
--- setup.py
-from gzip import READ
-from urllib import request
-
 from setuptools import find_packages, setup

-README = request.urlopen('https://raw.githubusercontent.com/ultralytics/yolov5/master/README.md').read().decode('utf-8')
+with open('README.md', encoding='utf-8') as f:
+    README = f.read()

--- yolov5/utils/general.py
+from importlib import metadata
-import pkg_resources as pkg
+from packaging.requirements import Requirement
+from packaging.version import parse as parse_version

 (in check_version)
-    current, minimum = (pkg.parse_version(x) for x in (current, minimum))
+    current, minimum = (parse_version(x) for x in (current, minimum))

 (in check_requirements)
-            requirements = [f'{x.name}{x.specifier}' for x in pkg.parse_requirements(f) if x.name not in exclude]
+            lines = [re.sub(r'(^|\s)#.*$', '', x).strip() for x in f]
+            parsed = [Requirement(x) for x in lines if x]
+            requirements = [f'{x.name}{x.specifier}' for x in parsed if x.name not in exclude]

-            pkg.require(r)
+            req = Requirement(r)
+            assert req.specifier.contains(metadata.version(req.name), prereleases=True)

--- yolov5/utils/loggers/__init__.py
-import pkg_resources as pkg
+from packaging.version import parse as parse_version
 (and replace all four uses of pkg.parse_version with parse_version)
```

Also add `packaging` to the package's `requirements.txt`, which the prototype did not do. One small behavior difference: `pkg.require()` also checked each package's own dependencies, and the replacement only checks the named package.

What was tested, on Windows with Python 3.12 and torch 2.7.1:

- The patched package builds a wheel with the README download removed.
- With `pkg_resources` blocked, to simulate `setuptools>=82`, the original package fails with "Could not import YOLOv5 functions".
- With `pkg_resources` blocked, the patched package loads MDv5a and gives detections identical to the original's (one image, CPU, 7 detections at a 0.005 threshold).
- The old and new requirements checks agree on every entry in the package's `requirements.txt`, plus a few extra cases.

Not tested: an environment that really has `setuptools>=82`, other operating systems, GPU inference, other models, and training, validation, or export.

### 4. Small fixes worth making at the same time

- Relax `protobuf<=3.20.1` in `requirements.txt`. Every MegaDetector user inherits this pin, and CI currently installs protobuf 3.20.1 because of it. The MDv5a test above ran with protobuf 6.32.1, so inference doesn't need the pin. TensorBoard logging during training was not checked.
- Replace the remaining `np.int` and `np.float` uses (in `utils/general.py`, `utils/dataloaders.py`, and `models/common.py`). NumPy removed these in 1.24. They aren't on MegaDetector's inference path, but they would crash if reached.
- Optionally, make the time limit in `non_max_suppression()` (`utils/general.py`) configurable. This is low value for MegaDetector, which already uses its own NMS for MDv5.

Keep the list short. The value of this package is that it doesn't change.

### 5. Publish it and switch over

- Publish a wheel as well as a source archive. The wheel is what stops pip from running any build code on users' machines.
- Update the dependency in `pyproject.toml`, `envs/requirements.txt`, `envs/environment-detector.yml`, and `envs/environment-detector-m1.yml`, and the comments that mention the package in `pyproject-utils.toml` and `pytorch_detector.py`.
- Remove `setuptools<82` from `pyproject.toml`, `envs/environment.yml`, `envs/environment-detector.yml`, and `envs/environment-detector-m1.yml` only after reading the next section.
- Test in a fresh environment, not an existing development environment: install from the wheel, confirm that `setuptools>=82` is installed, run the full test suite, and compare MDv5a and MDv5b results against the current release.

## Decisions for the user

### Conflict with SpeciesNet's yolov5 package

SpeciesNet (5.0.6) depends on a different PyPI package, `yolov5 >= 7.0.8, < 7.0.12`. Both packages install into the same `site-packages/yolov5` folder, so whichever is installed last overwrites the other's files, and uninstalling either one breaks both. pip doesn't warn about this. In the environment used to write this note, both were listed as installed, but the files were from `yolov5` 7.0.11, so local tests there were not testing the version that MegaDetector pins. The warning quoted in the `pkg-resources-deprecation` TODO item cites `general.py:34`, which also matches 7.0.11; in 0.1.1 the import is on line 31.

This already happens today, and a new package with the same import name would inherit it. It also means that our own copy does not fully solve the `pkg_resources` problem for people who use both tools: `yolov5` 7.0.11 imports `pkg_resources` too, and SpeciesNet has its own `setuptools<82` pin.

The clean fix is for SpeciesNet to depend on the new package too. It uses only a few functions (`letterbox`, `non_max_suppression`, `xyxy2xywhn`, and `scale_boxes` or `scale_coords`), and all of them exist in 0.1.1. That needs a SpeciesNet change and a check that its results don't change, so ask the user whether it is in scope.

The optional `yolov9pip` package also imports `pkg_resources`. If the setuptools pin is removed, users who run YOLOv9-based models will need to pin it themselves, or that package will need the same fix.

### Licensing

The package's PyPI metadata says Apache, but its `LICENSE` file is GPL-3.0, and so are the headers in its source files. The metadata looks like a mistake. YOLOv5 switched from GPL-3.0 to AGPL-3.0 in April 2023, so this snapshot predates the AGPL, as the comment in `pyproject.toml` says.

If we publish a copy, its metadata should say GPL-3.0, it should keep the `LICENSE` file and headers, and it should state that the files were modified and when. 

## Alternatives considered

- Do nothing beyond the CI retries. This is reasonable in the short term, since the errors are intermittent, but users stay exposed.
- Switch to the `yolov5` package (e.g. 7.0.13, which `pyproject.toml` describes as a compatible alternative). It has a wheel, which would fix the install failures, and a version that also satisfies SpeciesNet's range would remove the folder conflict. However, 7.0.11 still uses `pkg_resources` (later versions weren't checked), it adds dependencies such as boto3, roboflow, and sahi, and the license of any version released after April 2023 needs a close look. This is the main alternative if maintaining a package is unappealing.
- Put a stand-in for `pkg_resources` in `sys.modules`. This would allow newer setuptools versions, but does nothing for the install failures. The key would have to be `pkg_resources` (the TODO item says `package_resources`).
- Point `pyproject.toml` directly at a wheel URL. This isn't an option for released versions, because PyPI rejects packages with direct URL dependencies.
