% Octave port: MATLAB's save appends .mat to file names without an extension; Octave's does not.
function save(file, varargin)
  [~, ~, ext] = fileparts(file);
  if isempty(ext), file = [file '.mat']; end
  args = sprintf(', ''%s''', varargin{:});
  evalin('caller', sprintf('builtin(''save'', ''%s''%s);', file, args));
end
