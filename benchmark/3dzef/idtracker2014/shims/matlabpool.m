% Octave shim: no parallel pool (parfor runs serially).
function n = matlabpool(varargin)
  n = 0;
end
