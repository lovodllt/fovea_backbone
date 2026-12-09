function result = score_visdrone_vid(dataset_dir, result_dir, toolkit_dir)
% Author VID evaluation: pass dataset root, per-sequence TXT directory and toolkit.
% Frame names are 0000001.jpg etc; results must be score-sorted per frame/class.
% Original author routine evaluates frames represented in GT after ignore removal.
if nargin < 3, toolkit_dir = fullfile(fileparts(mfilename('fullpath')), 'author_vid_b5712fb'); end
addpath(toolkit_dir);
gt_dir = fullfile(dataset_dir, 'annotations');
seq_dir = fullfile(dataset_dir, 'sequences');
files = dir(fullfile(gt_dir, '*.txt'));
if isempty(files), error('No GT sequence TXT files'); end
names = {files.name}';
for i = 1:numel(names)
  if ~exist(fullfile(result_dir,names{i}), 'file'), error('Missing result: %s', names{i}); end
end
gt = cell(1,numel(names)); det = cell(1,numel(names));
for i = 1:numel(names)
  path = fullfile(result_dir,names{i}); entry = dir(path);
  if entry.bytes > 0 && ~isempty(strtrim(fileread(path)))
    [g,d] = saveAnnoRes(gt_dir,result_dir,seq_dir,1,names(i));
    gt{i}=g{1}; det{i}=d{1};
  else
    original = load(fullfile(gt_dir,names{i}));
    image = imread(fullfile(seq_dir,names{i}(1:end-4),'0000001.jpg'));
    [g,d] = dropObjectsInIgr(original,zeros(0,10),size(image,1),size(image,2));
    original_score=g(:,7); g(original_score==0,7)=1; g(original_score==1,7)=0;
    gt{i}=g; det{i}=reshape(d,0,10);
  end
end
[~,~,ap,ap50,ap75,ar1,ar10,ar100,ar500] = calcAccuracy(numel(names),gt,det);
result = struct('AP',ap,'AP50',ap50,'AP75',ap75,'AR1',ar1,'AR10',ar10,'AR100',ar100,'AR500',ar500);
disp(result);
end
