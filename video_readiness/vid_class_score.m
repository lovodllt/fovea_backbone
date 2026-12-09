function vid_class_score(matfile, class_id, output, ap_only)
% Preserve author sequence/frame order, matching, and global score reduction.
if nargin < 4, ap_only = false; end
load(matfile,'allgt','alldet');
ap = zeros(1,10); ar = zeros(10,4); weight = 0;
groupsG = {}; groupsD = {};
for s = 1:numel(allgt)
  gt = allgt{s}; det = alldet{s};
  frs = unique(gt(:,1)); count = numel(frs);
  if count == 0, continue; end
  g = gt(gt(:,8)==class_id,:); d = det(det(:,8)==class_id,:);
  weight = weight + ~isempty(g);
  [~, gf] = ismember(g(:,1), frs);
  [~, df] = ismember(d(:,1), frs);
  gg = grouped_rows(gf,count);
  dd = grouped_rows(df,count);
  for i = find(~cellfun(@isempty,gg) | ~cellfun(@isempty,dd))'
    groupsG{end+1} = g(gg{i},3:7);
    groupsD{end+1} = d(dd{i},3:7);
  end
end
lim = [1 10 100 500];
limits = 1:4;
if ap_only, limits = 4; end
thresholds = .5:.05:.95;
for t = 1:numel(thresholds)
  for j = limits
    partsG = cell(size(groupsG)); partsD = cell(size(groupsD));
    for i = 1:numel(groupsG)
      d = groupsD{i}; d = d(1:min(size(d,1),lim(j)),:);
      [g,d] = evalRes(groupsG{i},d,thresholds(t));
      partsG{i} = g(:,5); partsD{i} = d(:,5:6);
    end
    gtMatch = vertcat(partsG{:}); detMatch = vertcat(partsD{:},zeros(0,2));
    [~,ord] = sort(-detMatch(:,1));
    tp = cumsum(detMatch(ord,2)==1); rec = tp/max(1,numel(gtMatch));
    if ~isempty(rec), ar(t,j) = max(rec)*100; end
  end
  fp = cumsum(detMatch(ord,2)==0); prec = tp./max(1,fp+tp);
  ap(t) = VOCap(rec,prec)*100;
end
save('-mat7-binary',output,'ap','ar','weight');
end

function cells = grouped_rows(frame_group,count)
cells = cell(count,1);
[group, order] = sort(frame_group);
edges = [1; find(diff(group))+1; numel(group)+1];
for j = 1:numel(edges)-1
  first = edges(j); last = edges(j+1)-1;
  if first <= last && group(first)>0
    cells{group(first)} = sort(order(first:last));
  end
end
end
