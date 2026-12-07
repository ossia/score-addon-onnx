// Build a take -> preset -> preview graph in the real application.
// POSE_TAKE, POSE_PRESET: absolute paths. POSE_SCENE: optional .score to save.
var take = Util.environmentVariable('POSE_TAKE');
var preset = JSON.parse(Util.readFile(Util.environmentVariable('POSE_PRESET')));
if (!Util.isFile(take)) throw new Error('Missing POSE_TAKE');
var root = Score.rootInterval();
// Scene duration uses score's flicks; cover the entire 19.267 s take.
var seconds = Number(Util.environmentVariable('POSE_SECONDS') || '20');
if (!(seconds > 0)) throw new Error('Invalid POSE_SECONDS');
Score.setIntervalDuration(root, seconds * 705600000);
Score.setIntervalMaxDuration(root, seconds * 705600000);
var video = Score.createProcess(root, 'Video', '');
var pose = Score.createProcess(root, preset.Key.Uuid, '');
if (!video || !pose) throw new Error('Video or Pose Detector not registered');
video.path = take;
Score.loadPreset(pose, JSON.stringify(preset));
if (!Score.createCable(Score.outlet(video, 0), Score.inlet(pose, 0)))
    throw new Error('Cannot cable video to pose detector');
Score.createDevice('Window', '5a181207-7d40-4ad8-814e-879fcdf8cc31', {});
Score.setAddress(Score.outlet(pose, 0), 'Window:/');
var save = Util.environmentVariable('POSE_SCENE');
if (save) Score.saveAs(save);
console.log('Pose scene: ' + preset.Name + ' <- ' + video.path);
Qt.exit(0);
