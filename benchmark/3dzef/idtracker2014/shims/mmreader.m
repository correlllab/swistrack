% Octave shim: idTracker's video objects read raw 8-bit grayscale video (FILE, with "W H FPS" in FILE.txt).
function obj = mmreader(file)
  meta = load('-ascii', [file '.txt']);
  info = dir(file);
  obj = struct('file', file, 'Width', meta(1), 'Height', meta(2), 'FrameRate', meta(3), ...
               'NumberOfFrames', info.bytes / (meta(1) * meta(2)));
end
