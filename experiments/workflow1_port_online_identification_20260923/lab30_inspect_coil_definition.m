% Read-only check of coil excitation semantics in the existing COMSOL model.
warning('off', 'all');
restoredefaultpath;
addpath('F:\comsol\COMSOL64\Multiphysics\mli');
mphstart(62064);
import com.comsol.model.util.*
model = ModelUtil.model('model1');
for k = [1 2 28 29 30 56]
    f = model.component('comp1').physics('mf').feature(sprintf('coil%d', k));
    fprintf('WF1_COIL %d label=%s type=%s\n', k, char(f.label), char(f.getType));
    keys = cell(f.properties);
    for j = 1:numel(keys)
        name = char(keys{j});
        if contains(lower(name), {'turn','coil','current','wire','area','direction','number'}) || strcmp(name, 'N')
            try
                fprintf('WF1_COIL_PROPERTY %d %s=%s\n', k, name, char(f.getString(name)));
            catch
            end
        end
    end
end
