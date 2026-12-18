MotivaSCI — Windows build kit
=============================

Included:
- motiva-no-baseline.py: your supplied source, with only the CSV output folder changed
  to %LOCALAPPDATA%\MotivaSCI\data so an installed app can write logs without
  requiring administrator permissions.
- MotivaSCI.spec: PyInstaller onedir packaging recipe.
- build_windows.bat: creates the portable distribution in dist\MotivaSCI.
- installer\MotivaSCI.iss: Inno Setup recipe for a Windows installer.
- requirements.txt: Python build dependencies.

Required video files (not included in this kit):
- car-ani-right.mp4
- Car-Plantar-Flexion.mp4
- plantar_flexion.mp4

Place those three exact files beside build_windows.bat before building.

Build machine:
- Windows 10/11 x64
- Python 3.10, 64-bit
- Internet access for pip installation
- Inno Setup 6 (only needed to create the Setup.exe installer)

Steps:
1. Install Python 3.10 x64 and Inno Setup 6.
2. Copy the three MP4 files into this folder.
3. Double-click build_windows.bat.
4. Portable build: copy the entire dist\MotivaSCI folder to another Windows PC.
5. Installer: open installer\MotivaSCI.iss in Inno Setup Compiler and click Compile.

Important:
- PyInstaller builds are OS- and architecture-specific. This Windows build must be
  performed on Windows; a Linux build environment cannot produce a reliable Windows
  PsychoPy executable.
- This kit is build configuration, not a prebuilt EXE. PsychoPy is not installed in
  this current build environment, and the experiment videos were not present, so a
  real executable/installer has not been built or runtime-tested here.
- LSL support remains optional at runtime; pylsl is included in the build dependencies.
- Event and timing CSVs are saved automatically under:
  %LOCALAPPDATA%\MotivaSCI\data
- The experiment source remains responsible for its existing task order, timing,
  countdowns, phase transitions, skip/abort behavior, and event/timing logging.
