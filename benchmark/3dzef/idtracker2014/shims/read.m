% read(obj, k) returns frame k (H x W); read(obj, [a b]) returns frames a..b (H x W x 1 x N).
function video = read(obj, k)
  if numel(k) == 1, k = [k k]; end
  n = k(2) - k(1) + 1;
  fid = fopen(obj.file, 'r');
  fseek(fid, (k(1) - 1) * obj.Width * obj.Height, 'bof');
  data = fread(fid, obj.Width * obj.Height * n, 'uint8=>uint8');
  fclose(fid);
  video = permute(reshape(data, obj.Width, obj.Height, 1, n), [2 1 3 4]);
end
