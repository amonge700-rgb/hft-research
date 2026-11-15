function compile_components()
root = fileparts(mfilename('fullpath'));
cd(root);
try
    ssc_build('wf1comsol');
    load_system('wf1comsol_lib');
    names = find_system('wf1comsol_lib','SearchDepth',2,'Type','Block');
    fprintf('WF1_COMPONENTS_COMPILED\n');
    for k = 1:numel(names), fprintf('BLOCK %s\n',names{k}); end
catch ex
    fprintf(2,'WF1_COMPONENTS_FAIL %s\n',getReport(ex,'extended','hyperlinks','off'));
    rethrow(ex);
end
end
