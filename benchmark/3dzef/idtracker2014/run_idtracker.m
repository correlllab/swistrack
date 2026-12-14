% Runs the original idTracker (2014, Beta branch) in batch mode under GNU Octave.
% Usage: octave-cli -W run_idtracker.m IDTRACKER_DIR RUN_DIR N_ANIMALS THRESHOLD MIN_PIXELS
% RUN_DIR contains video.raw (8-bit grayscale frames) and video.raw.txt (width height fps).
args = argv();
idtracker = args{1}; rundir = args{2}; n = str2double(args{3}); thr = str2double(args{4}); minpix = str2double(args{5});
here = fileparts(mfilename('fullpath'));
addpath(idtracker); addpath(fullfile(here, 'shims'));
pkg load image
set(0, 'DefaultFigureVisible', 'off');
save_default_options('-binary');
cd(rundir);
if rundir(end) ~= filesep, rundir(end+1) = filesep; end
datosegm = idTracker(rundir, 'video.raw', [], n, thr, false, [], false, [], [], true);
datosegm.muestrapanel = false;
datosegm.umbral_npixels = minpix;
datosegm.mascara = true(datosegm.tam);
datosegm.borde = false(datosegm.tam);
datosegm.borde([1 end], :) = true; datosegm.borde(:, [1 end]) = true;
t = tic;
datosegm = idTracker(datosegm);
printf('idTracker finished in %.1f s\n', toc(t));
