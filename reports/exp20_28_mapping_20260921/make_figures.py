from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2] / "experiments"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

BLUE = "#3977A8"
TEAL = "#2A8C82"
ORANGE = "#E68A2E"
RED = "#C44E52"
PURPLE = "#7563A8"
GREY = "#7A7A7A"
LIGHT = "#EEF3F6"


def load_summary(exp):
    path = next(ROOT.glob(f"{exp}_*/results/summary.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def roadmap():
    fig, ax = plt.subplots(figsize=(15.2, 7.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.text(0.1, 6.85, "EXP20–28：从高保真教师模型到物理模态反演", fontsize=21, weight="bold")
    ax.text(0.1, 6.48, "核心结论：EXP20–22建立共同基础；EXP26A支撑逐匝正向建模；EXP23–25、27–28逐步界定并重构反向辨识任务。", fontsize=11.5, color="#333333")

    items = [
        (20, "COMSOL逐匝\n教师矩阵", "建立 8×8 C/L 真值\n验证矩阵物理合法性", "foundation"),
        (21, "COMSOL→GNN\n最小闭环", "12几何、低维参数\n证明闭环可运行", "foundation"),
        (22, "模型失配\n鲁棒反演", "引入损耗/探头/噪声\nAI未超过纯物理", "foundation"),
        (23, "逐边选择\n与更新", "静态重要边可学\n动态逐边定位失败", "inverse"),
        (24, "Fisher\n低秩审计", "56维仅约3个强方向\n失败源于信息上限", "inverse"),
        (25, "DAB时域\n可观测性", "多独立窗口恢复Y\n不增加内部信息维数", "inverse"),
        (26, "任务保持\n图压缩", "C可稀疏\nM需PSD模态化", "forward"),
        (27, "在线低维\n模态辨识", "磁模态较可见\n电容方向仍弱", "inverse"),
        (28, "物理模态\nFisher筛选", "定义7个物理方向\n给出3–5模态子集", "inverse"),
    ]
    colors = {"foundation": GREY, "forward": TEAL, "inverse": BLUE}
    y = 5.55
    xs = np.linspace(0.55, 9.35, len(items))
    for x, (num, title, note, kind) in zip(xs, items):
        box = FancyBboxPatch((x-0.45, y-0.63), 0.9, 1.26,
                             boxstyle="round,pad=0.04,rounding_size=0.06",
                             linewidth=1.4, edgecolor=colors[kind], facecolor="white")
        ax.add_patch(box)
        ax.text(x, y+0.38, f"EXP{num}", ha="center", va="center", fontsize=11, weight="bold", color=colors[kind])
        ax.text(x, y+0.03, title, ha="center", va="center", fontsize=7.6, weight="bold")
        ax.text(x, y-0.36, note, ha="center", va="center", fontsize=7.5, color="#444444")
        if x != xs[-1]:
            ax.add_patch(FancyArrowPatch((x+0.46, y), (x+(xs[1]-xs[0])-0.46, y), arrowstyle="-|>", mutation_scale=10, lw=1, color="#999999"))

    ax.text(0.25, 3.95, "共同基础", fontsize=13, weight="bold", color=GREY)
    ax.add_patch(FancyBboxPatch((0.25, 2.65), 3.0, 1.02, boxstyle="round,pad=0.07", facecolor="#F2F2F2", edgecolor=GREY))
    ax.text(1.75, 3.15, "EXP20–22\n高保真矩阵、几何数据集、低维反演与模型失配基线", ha="center", va="center", fontsize=10)

    ax.text(3.7, 3.95, "文章②：逐匝正向建模", fontsize=13, weight="bold", color=TEAL)
    ax.add_patch(FancyBboxPatch((3.7, 2.65), 2.6, 1.02, boxstyle="round,pad=0.07", facecolor="#E9F5F2", edgecolor=TEAL))
    ax.text(5.0, 3.15, "EXP20 + EXP26A\n完整教师模型 → C稀疏 + M低秩/模态", ha="center", va="center", fontsize=10)

    ax.text(6.75, 3.95, "文章③：逐匝反向辨识", fontsize=13, weight="bold", color=BLUE)
    ax.add_patch(FancyBboxPatch((6.75, 2.65), 3.0, 1.02, boxstyle="round,pad=0.07", facecolor="#EAF2F8", edgecolor=BLUE))
    ax.text(8.25, 3.15, "EXP23–25 + EXP27–28\n逐边失败 → 信息边界 → 物理模态低维反演", ha="center", va="center", fontsize=10)

    ax.add_patch(FancyArrowPatch((3.25, 3.15), (3.65, 3.15), arrowstyle="-|>", mutation_scale=13, color="#777777"))
    ax.add_patch(FancyArrowPatch((6.3, 3.15), (6.7, 3.15), arrowstyle="-|>", mutation_scale=13, color="#777777"))

    ax.text(0.25, 1.95, "目前最重要的三条边界", fontsize=13, weight="bold")
    limits = [
        ("端口重构", "多窗口可以恢复两端口导纳", TEAL),
        ("内部逐边", "两端口观测不足以唯一恢复56条边", RED),
        ("合理目标", "保留完整逐匝结构，只在线更新3–5个物理模态", BLUE),
    ]
    for i, (head, body, c) in enumerate(limits):
        x = 0.25 + i*3.2
        ax.add_patch(FancyBboxPatch((x, 0.55), 2.85, 1.08, boxstyle="round,pad=0.07", facecolor="white", edgecolor=c, linewidth=1.7))
        ax.text(x+0.18, 1.35, head, fontsize=11, weight="bold", color=c)
        ax.text(x+0.18, 0.92, body, fontsize=9.3, wrap=True)
    save(fig, "fig01_exp20_28_roadmap")


def evidence_dashboard():
    s21, s22, s23, s25 = [load_summary(f"experiment{x}") for x in (21, 22, 23, 25)]
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.2))
    fig.suptitle("关键实验结果：能力提升与信息边界同时出现", fontsize=18, weight="bold", y=1.01)

    ax = axs[0,0]
    vals = [100*s21["nominal_response_relative_error"], 100*s21["test_response_relative_error"]]
    ax.bar(["标称模型", "GNN低维更新"], vals, color=[GREY, BLUE])
    ax.set_ylabel("测试集端口响应误差 (%)")
    ax.set_title("a  EXP21：闭环可运行，但仅为仿真可行性")
    for i,v in enumerate(vals): ax.text(i, v+0.12, f"{v:.2f}%", ha="center", weight="bold")

    ax = axs[0,1]
    methods = [r["method"] for r in s22["results"]]
    theta = [r["theta_mae"] for r in s22["results"]]
    response = [100*r["response_error"] for r in s22["results"]]
    x=np.arange(len(methods)); w=.36
    ax.bar(x-w/2, theta, width=w, label="参数MAE", color=ORANGE)
    ax2=ax.twinx(); ax2.bar(x+w/2, response, width=w, label="端口误差", color=BLUE, alpha=.82)
    ax.set_xticks(x, [m.replace(" ", "\n") for m in methods], fontsize=8)
    ax.set_ylabel("参数 MAE"); ax2.set_ylabel("端口响应误差 (%)")
    ax.set_title("b  EXP22：模型失配下，AI未超过纯物理反演")
    lines=ax.get_legend_handles_labels(); lines2=ax2.get_legend_handles_labels()
    ax.legend(lines[0]+lines2[0],lines[1]+lines2[1],loc="upper right",fontsize=8)

    ax = axs[1,0]
    labels=["C静态重要边\nRecall", "M静态重要边\nRecall", "C动态变化边\nF1", "M动态变化边\nF1"]
    vals=[s23["topology_recall_C"],s23["topology_recall_M"],s23["update_f1_C"],s23["update_f1_M"]]
    cols=[TEAL,TEAL,RED,RED]
    ax.bar(labels, vals, color=cols)
    ax.axhline(s23["random_update_f1"], ls="--", color="#555555", lw=1, label="动态随机基线")
    ax.set_ylim(0,1); ax.set_ylabel("Score")
    ax.set_title("c  EXP23：静态结构可学，不等于动态逐边可辨")
    for i,v in enumerate(vals): ax.text(i,v+.025,f"{v:.3f}",ha="center",fontsize=9,weight="bold")
    ax.legend(fontsize=8)

    ax = axs[1,1]
    cases=["多独立窗口","重复退化窗口","单窗口"]
    cond=[s25["metrics"][k]["median_excitation_condition"] for k in ("multi_pwm","degenerate_pwm","single_pwm")]
    yerr=[100*s25["metrics"][k]["y_measurement_error"] for k in ("multi_pwm","degenerate_pwm","single_pwm")]
    x=np.arange(3)
    ax.semilogy(x,cond,"o-",color=PURPLE,lw=2,label="激励矩阵条件数")
    ax.set_xticks(x,cases); ax.set_ylabel("条件数（对数轴）")
    ax2=ax.twinx(); ax2.plot(x,yerr,"s--",color=RED,lw=1.8,label="Y测量误差")
    ax2.set_ylabel("两端口Y测量误差 (%)")
    ax.set_title("d  EXP25：独立运行窗口解决端口矩阵恢复")
    l1=ax.get_legend_handles_labels(); l2=ax2.get_legend_handles_labels()
    ax.legend(l1[0]+l2[0],l1[1]+l2[1],loc="center left",fontsize=8)
    fig.tight_layout()
    save(fig, "fig02_key_evidence_dashboard")


def forward_dashboard():
    s26=load_summary("experiment26a")
    sizes=["4+4","8+8","16+16","32+32"]
    c_disp=[s26["best_at_80pct"][str(n)]["C_only"]["displacement_current_error_pct_mean"] for n in (4,8,16,32)]
    m_port=[s26["best_at_80pct"][str(n)]["M_only"]["port_error_pct_mean"] for n in (4,8,16,32)]
    m_node=[s26["best_at_80pct"][str(n)]["M_only"]["node_voltage_error_pct_mean"] for n in (4,8,16,32)]
    solve=[s26["best_at_80pct"][str(n)]["C_only"]["solve_ms_mean"] for n in (4,8,16,32)]
    fig,axs=plt.subplots(1,3,figsize=(14,4.4))
    fig.suptitle("EXP20 + EXP26A：逐匝正向建模的结构化压缩证据",fontsize=17,weight="bold",y=1.03)
    ax=axs[0]; ax.bar(sizes,c_disp,color=TEAL); ax.set_ylabel("位移电流误差 (%)"); ax.set_title("a  保留80% C边");
    for i,v in enumerate(c_disp): ax.text(i,v+.25,f"{v:.2f}",ha="center",fontsize=9)
    ax.text(.02,.96,"端口与节点误差近零，\n但局部位移电流仍有3%–8%误差",transform=ax.transAxes,va="top",fontsize=8.5,color="#333")
    ax=axs[1]; x=np.arange(4); ax.bar(x-.18,m_port,.36,label="端口",color=RED); ax.bar(x+.18,m_node,.36,label="节点电压",color=ORANGE); ax.set_xticks(x,sizes); ax.set_ylabel("误差 (%)"); ax.set_title("b  直接删除20% M边"); ax.legend(fontsize=8)
    ax.text(.02,.96,"误差大且不稳定：\nM必须用PSD保持的低秩/模态表示",transform=ax.transAxes,va="top",fontsize=8.5,color="#333")
    ax=axs[2]; ax.plot(sizes,solve,"o-",color=BLUE,lw=2); ax.set_ylabel("稠密求解时间 (ms)"); ax.set_title("c  当前尚无计算加速");
    for i,v in enumerate(solve): ax.text(i,v+5,f"{v:.1f}",ha="center",fontsize=9)
    ax.text(.02,.96,"删边后仍用稠密求解器，\n因此本实验只证明“可约简性”",transform=ax.transAxes,va="top",fontsize=8.5,color="#333")
    fig.tight_layout(); save(fig,"fig03_forward_model_evidence")


def inverse_dashboard():
    s27=load_summary("experiment27")
    s28=load_summary("experiment28")
    fig,axs=plt.subplots(2,2,figsize=(13.5,8.2))
    fig.suptitle("EXP24 + EXP27 + EXP28：从逐边失败收敛到物理模态反演",fontsize=18,weight="bold",y=1.01)
    ax=axs[0,0]
    sv=[5.33,.672,.110,1.12e-6]
    ax.semilogy(range(1,5),sv,"o-",color=RED,lw=2); ax.set_xticks(range(1,5)); ax.set_xlabel("模态序号"); ax.set_ylabel("奇异值"); ax.set_title("a  EXP24：56维逐边空间仅约3个强方向")
    ax.axvline(3.5,ls="--",color="#555");
    ax=axs[0,1]
    # Use the finalized three-coordinate table documented in the stage report.
    # The retained summary.json contains a later 5-D rerun and is explicitly
    # audited as an artifact-version inconsistency in the accompanying report.
    methods=["physics3","fisher3","spectral_gnn","gnn_physics"]
    prm=[0.1934,0.1934,0.0738,0.1976]
    rsp=[0.612,0.612,4.354,0.569]
    x=np.arange(4); w=.36
    ax.bar(x-w/2,prm,w,label="参数RMSE",color=ORANGE)
    ax2=ax.twinx(); ax2.bar(x+w/2,rsp,w,label="端口误差",color=BLUE,alpha=.82)
    ax.set_xticks(x,["物理","Fisher-3","谱GNN","GNN+物理"],fontsize=8); ax.set_ylabel("参数 RMSE"); ax2.set_ylabel("端口误差 (%)"); ax.set_title("b  EXP27：低端口误差不保证参数正确")
    l1=ax.get_legend_handles_labels(); l2=ax2.get_legend_handles_labels(); ax.legend(l1[0]+l2[0],l1[1]+l2[1],fontsize=8,loc="upper right")
    ax=axs[1,0]
    sv=s28["aggregate_singular_values"]
    ax.semilogy(range(1,len(sv)+1),sv,"o-",color=BLUE,lw=2); ax.set_xlabel("物理模态序号"); ax.set_ylabel("聚合奇异值"); ax.set_title("c  EXP28：7个物理候选仍呈明显层级")
    ax.axvspan(1,3,color=TEAL,alpha=.12,label="强/可用方向"); ax.legend(fontsize=8)
    ax=axs[1,1]
    ks=[3,4,5]
    cond=[s28["recommended_subsets"][str(k)]["condition_number"] for k in ks]
    sig=[s28["recommended_subsets"][str(k)]["sigma_min"] for k in ks]
    ax.plot(ks,cond,"o-",color=RED,lw=2,label="条件数"); ax.set_xlabel("保留物理模态数"); ax.set_ylabel("条件数")
    ax2=ax.twinx(); ax2.plot(ks,sig,"s--",color=TEAL,lw=2,label="最小奇异值"); ax2.set_ylabel("最小奇异值")
    ax.set_xticks(ks); ax.set_title("d  模态越多，独立可辨识性反而快速恶化")
    l1=ax.get_legend_handles_labels(); l2=ax2.get_legend_handles_labels(); ax.legend(l1[0]+l2[0],l1[1]+l2[1],fontsize=8,loc="center right")
    fig.tight_layout(); save(fig,"fig04_inverse_model_evidence")


if __name__ == "__main__":
    roadmap()
    evidence_dashboard()
    forward_dashboard()
    inverse_dashboard()
    print(OUT)
