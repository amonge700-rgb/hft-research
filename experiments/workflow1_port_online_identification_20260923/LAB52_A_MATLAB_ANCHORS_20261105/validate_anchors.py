import hashlib, json
from pathlib import Path
import numpy as np

lab=Path(__file__).resolve().parent
records=[]; hashes={}
for i in range(1,13):
    rec=json.loads((lab/f"cfg_{i:02d}.json").read_text(encoding="utf-8"))
    path=lab/rec["csv"]; data=np.loadtxt(path,delimiter=",")
    assert data.shape==(6001,6) and np.isfinite(data).all()
    assert np.allclose(np.diff(data[:,0]),5e-9,rtol=1e-8,atol=1e-14)
    records.append(rec); hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
manifest={"experiment":lab.name,"status":"complete","configs":len(records),"rows_per_config":6001,
    "columns":["t_s","vp_V","vs_V","vps_V","ip_A","is_A"],"sample_dt_s":5e-9,
    "source_model_unchanged_asserted_per_process":True,"records":records,"sha256":hashes}
(lab/"ANCHOR_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
report=f"""# LAB52 报告：路线 A 闭环锚点\n\n- 状态：完成，12/12 个 MATLAB/Simscape 独立进程成功。\n- 数据：每例 6001×6，5 ns，50–80 us，无 NaN/Inf。\n- 覆盖：3 组三电容 × 4 个幅值/相位工作点。\n- 隔离：每个配置在全新 MATLAB 进程运行；每次均断言源模型大小与修改时间不变。\n- 异常：同一 MATLAB 会话的第二次仿真会触发控制器内部 Bias 索引冲突，已记录于 `RUN_ATTEMPT.md`；最终数据不含失败尝试。\n\n这些锚点可作为 LAB53/LAB54 的闭环外部数据基础，但仍是仿真数据，不等同于硬件测量。\n"""
(lab/"REPORT.md").write_text(report,encoding="utf-8")
print(json.dumps({"status":"ok","configs":len(records),"rows":sum(r["rows"] for r in records)}))
