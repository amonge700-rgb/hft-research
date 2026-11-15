root = fileparts(mfilename('fullpath'));
if ~exist('wf1_input_mat','var')
    wf1_input_mat = 'closedloop_10us_ports.mat';
end
load(fullfile(root,wf1_input_mat),'tp','vp','ts','vs','ti','ip','tj','is');
assert(numel(tp)==numel(ts) && numel(tp)==numel(ti) && numel(tp)==numel(tj));
assert(max(abs(tp(:)-ts(:)))<1e-12 && max(abs(tp(:)-ti(:)))<1e-12 && max(abs(tp(:)-tj(:)))<1e-12);
data = [tp(:),vp(:),vs(:),ip(:),is(:)];
assert(all(isfinite(data(:))) && all(diff(data(:,1))>=0));
csv_name = strrep(wf1_input_mat,'.mat','.csv');
writematrix(data,fullfile(root,csv_name));
fields = whos('-file',fullfile(root,wf1_input_mat));
if any(strcmp({fields.name},'vterm'))
    node = load(fullfile(root,wf1_input_mat),'tnode','vterm');
    assert(numel(node.tnode)==size(node.vterm,1));
    assert(max(abs(node.tnode(:)-tp(:)))<1e-12);
    writematrix([node.tnode(:),node.vterm], ...
        fullfile(root,strrep(csv_name,'.csv','_vterm.csv')));
    fprintf('WF1_TERMINAL_CSV_OK n=%d\n',numel(node.tnode));
end
fprintf('WF1_EXPORT_OK n=%d dt_median=%.9g ip_peak=%.9g is_peak=%.9g\n', ...
    size(data,1),median(diff(data(:,1))),max(abs(ip)),max(abs(is)));
