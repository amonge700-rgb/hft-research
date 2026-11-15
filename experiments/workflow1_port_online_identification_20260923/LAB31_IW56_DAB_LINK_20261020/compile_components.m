function compile_components()
root = fileparts(mfilename('fullpath'));
cd(root);
addpath(root, '-begin');
ssc_build('wf1iw');
load_system('wf1iw_lib');
blocks = find_system('wf1iw_lib', 'SearchDepth', 2, 'Type', 'Block');
assert(any(contains(blocks, 'coupled_inductor_fullL_56')));
assert(any(contains(blocks, 'matrix_capacitance_58')));
fprintf('WF1_LAB31_COMPONENTS_COMPILED %s\n', root);
end
