% Read-only LiveLink probe of the already loaded laboratory magnetic model.
warning('off', 'all');
restoredefaultpath;
addpath('F:\comsol\COMSOL64\Multiphysics\mli');
mphstart(62064);
import com.comsol.model.util.*
disp('WF1_TAGS_BEGIN');
disp(cell(ModelUtil.tags));
model = ModelUtil.model('model1');
disp('WF1_FREQ_BEGIN');
disp(char(model.study('std1').feature('freq').getString('plist')));
disp('WF1_COIL_VOLTAGES_BEGIN');
disp(mphglobal(model, {'mf.ICoil_1','mf.ICoil_29','mf.VCoil_1','mf.VCoil_29','mf.LCoil_1','mf.LCoil_29'}, 'dataset', 'dset1'));
