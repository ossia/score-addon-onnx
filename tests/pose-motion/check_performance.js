// score --no-gui --no-restore --wait 0 --script .../check_performance.js
// POSE_PROFILES: JSON array of .scp objects, POSE_READBACK: new output path.
// Reuse one process so an inherited value from a previous profile is visible.
var profiles = JSON.parse(Util.readFile(Util.environmentVariable('POSE_PROFILES')));
var pose = Score.createProcess(Score.rootInterval(), profiles[0].Key.Uuid, '');
if (!pose) throw new Error('Pose Detector not registered');
var saved = [];
for (var i = 0; i < profiles.length; ++i) {
    Score.loadPreset(pose, JSON.stringify(profiles[i]));
    saved.push(JSON.parse(Score.savePreset(pose)));
}
Util.writeFile(Util.environmentVariable('POSE_READBACK'), JSON.stringify(saved));
Qt.exit(0);
