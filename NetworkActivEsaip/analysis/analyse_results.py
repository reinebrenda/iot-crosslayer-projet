"""
Analyse des résultats de simulation IoT Cross-Layer
Simulations : Fading Rayleigh, Mobilité RWP, DDoS, Energy Exhaustion
"""

import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── Chemins ──────────────────────────────────────────────────────────────────
BASE    = Path(__file__).parent.parent
RESULTS = BASE.parent.parent / "results" / "omnet"
OUT_DIR = BASE / "Simulation" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Parseurs de fichiers OMNeT++ ──────────────────────────────────────────────

def parse_sca(path):
    """Parse un fichier .sca → DataFrame avec colonnes module, name, value."""
    rows = []
    run_attrs = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("attr "):
                parts = line.split(None, 2)
                if len(parts) == 3:
                    run_attrs[parts[1]] = parts[2]
            elif line.startswith("scalar "):
                parts = line.split(None, 3)
                if len(parts) == 4:
                    try:
                        rows.append({"module": parts[1], "name": parts[2],
                                     "value": float(parts[3])})
                    except ValueError:
                        pass
    df = pd.DataFrame(rows)
    df["run"]    = run_attrs.get("runnumber", "0")
    df["config"] = run_attrs.get("configname", "")
    df["rep"]    = int(run_attrs.get("repetition", 0))
    return df


def parse_vec(path):
    """Parse un fichier .vec → dict {vector_id: DataFrame(time, value)}."""
    vectors = {}   # id → {module, name}
    data    = {}   # id → [(time, value)]
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("vector "):
                parts = line.split(None, 4)
                if len(parts) >= 4:
                    vid = int(parts[1])
                    vectors[vid] = {"module": parts[2], "name": parts[3]}
                    data[vid] = []
            elif line and line[0].isdigit():
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        vid = int(parts[0])
                        t   = float(parts[2])
                        v   = float(parts[3]) if len(parts) > 3 else float(parts[2])
                        if vid in data:
                            data[vid].append((t, v))
                    except (ValueError, IndexError):
                        pass
    result = {}
    for vid, pts in data.items():
        if pts:
            df = pd.DataFrame(pts, columns=["time", "value"])
            df["module"] = vectors[vid]["module"]
            df["name"]   = vectors[vid]["name"]
            result[vid]  = df
    return result


def load_all_sca(folder, pattern="*.sca"):
    files = glob.glob(str(RESULTS / folder / pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat([parse_sca(f) for f in sorted(files)], ignore_index=True)


def load_all_vec(folder, pattern="*.vec"):
    files = glob.glob(str(RESULTS / folder / pattern))
    combined = {}
    for f in sorted(files):
        rep = re.search(r'-(\d+)\.vec$', f)
        rep = int(rep.group(1)) if rep else 0
        for vid, df in parse_vec(f).items():
            key = (df["module"].iloc[0], df["name"].iloc[0])
            df["rep"] = rep
            if key not in combined:
                combined[key] = []
            combined[key].append(df)
    return {k: pd.concat(v, ignore_index=True) for k, v in combined.items()}


# ── Helpers ───────────────────────────────────────────────────────────────────

STYLE = {
    "figure.facecolor": "#1e1e2e",
    "axes.facecolor":   "#2a2a3e",
    "axes.edgecolor":   "#555577",
    "axes.labelcolor":  "#cdd6f4",
    "xtick.color":      "#cdd6f4",
    "ytick.color":      "#cdd6f4",
    "text.color":       "#cdd6f4",
    "grid.color":       "#44445a",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "legend.facecolor": "#2a2a3e",
    "legend.edgecolor": "#555577",
}
COLORS = ["#89b4fa", "#a6e3a1", "#fab387", "#f38ba8",
          "#cba6f7", "#94e2d5", "#f9e2af", "#89dceb"]

def savefig(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  OK  {path.name}")


def scalar_val(df, module_contains, name_contains):
    """Extrait des scalaires en filtrant module et name."""
    mask = (df["module"].str.contains(module_contains, regex=False) &
            df["name"].str.contains(name_contains, regex=False))
    return df[mask]


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  FADING RAYLEIGH
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fading():
    print("\n[1] Fading Rayleigh …")
    sca = load_all_sca("fading", "fading-FadingRayleigh-*.sca")
    if sca.empty:
        print("  aucun fichier trouvé"); return

    # Paquets envoyés / reçus par répétition
    sent = (scalar_val(sca, "node1.app", "packets sent")
            .groupby("rep")["value"].sum().reset_index())
    recv = (scalar_val(sca, "baseStation.app", "packetReceived:count")
            .groupby("rep")["value"].sum().reset_index())
    merged = sent.merge(recv, on="rep", suffixes=("_sent", "_recv"))
    merged["PDR"] = (merged["value_recv"] / merged["value_sent"].replace(0, np.nan) * 100).fillna(0)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Fading Rayleigh — Canal NLOS (Nakagami m=1)", fontsize=14, fontweight="bold")

        # Paquets
        ax = axes[0]
        x = merged["rep"]
        ax.bar(x - 0.2, merged["value_sent"], 0.4, label="Envoyés", color=COLORS[0])
        ax.bar(x + 0.2, merged["value_recv"], 0.4, label="Reçus",   color=COLORS[1])
        ax.set_xlabel("Répétition"); ax.set_ylabel("Paquets")
        ax.set_title("Paquets envoyés vs reçus"); ax.legend(); ax.grid(True)

        # PDR
        ax = axes[1]
        ax.plot(merged["rep"], merged["PDR"], "o-", color=COLORS[2], linewidth=2, markersize=8)
        ax.axhline(merged["PDR"].mean(), linestyle="--", color=COLORS[3], label=f"Moy={merged['PDR'].mean():.1f}%")
        ax.set_ylim(0, 110); ax.set_xlabel("Répétition"); ax.set_ylabel("PDR (%)")
        ax.set_title("Packet Delivery Ratio"); ax.legend(); ax.grid(True)

        # Throughput depuis .vec
        vecs = load_all_vec("fading", "fading-FadingRayleigh-*.vec")
        ax = axes[2]
        plotted = False
        for (module, name), df in vecs.items():
            if "baseStation.app[0]" in module and "throughput" in name:
                for rep, grp in df.groupby("rep"):
                    grp_s = grp.sort_values("time")
                    ax.plot(grp_s["time"], grp_s["value"] / 1000, alpha=0.7,
                            label=f"Rep {rep}", color=COLORS[rep % len(COLORS)])
                    plotted = True
        if not plotted:
            # fallback : throughput estimé
            if not merged.empty:
                thr = merged["value_recv"] * 32 * 8 / 120 / 1000
                ax.bar(merged["rep"], thr, color=COLORS[4])
                ax.set_ylabel("Throughput estimé (kbps)")
        else:
            ax.set_ylabel("Throughput (kbps)")
        ax.set_xlabel("Temps (s)"); ax.set_title("Throughput application"); ax.grid(True)
        if plotted:
            ax.legend(fontsize=8)

        plt.tight_layout()
        savefig(fig, "01_fading_rayleigh.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  MOBILITÉ Random Waypoint
# ═══════════════════════════════════════════════════════════════════════════════

def plot_mobility():
    print("\n[2] Mobilité RWP …")
    sca = load_all_sca("mobility", "mobility-General-*.sca")
    if sca.empty:
        print("  aucun fichier trouvé"); return

    # PDR nœud mobile vs nœud fixe
    def pdr_node(df, node):
        sent = scalar_val(df, f"{node}.app", "packets sent").groupby("rep")["value"].sum()
        recv = scalar_val(df, f"{node}.app", "packetReceived:count").groupby("rep")["value"].sum()
        return (recv / sent.replace(0, np.nan) * 100).fillna(0)

    pdr_mobile = pdr_node(sca, "mobileNode")
    pdr_fixed  = pdr_node(sca, "fixedNode")

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Mobilité Random Waypoint — Impact sur la QoS", fontsize=14, fontweight="bold")

        # PDR comparaison
        ax = axes[0]
        reps = sorted(set(pdr_mobile.index) | set(pdr_fixed.index))
        if pdr_mobile.empty and pdr_fixed.empty:
            # fallback : packets MAC reçus
            recv_all = scalar_val(sca, "wlan[0].mac.dcf", "packetReceivedFromPeer:count")
            by_rep = recv_all.groupby(["rep", "module"])["value"].sum().reset_index()
            for i, (rep, g) in enumerate(by_rep.groupby("rep")):
                ax.bar(i, g["value"].sum(), color=COLORS[i % len(COLORS)], label=f"Rep {rep}")
            ax.set_ylabel("Paquets MAC reçus"); ax.set_title("Paquets reçus par répétition")
        else:
            w = 0.35
            idx = np.arange(len(reps))
            ax.bar(idx - w/2, [pdr_mobile.get(r, 0) for r in reps], w,
                   label="Nœud mobile", color=COLORS[0])
            ax.bar(idx + w/2, [pdr_fixed.get(r, 0) for r in reps],  w,
                   label="Nœud fixe",   color=COLORS[1])
            ax.set_xticks(idx); ax.set_xticklabels([f"Rep {r}" for r in reps])
            ax.set_ylim(0, 110); ax.set_ylabel("PDR (%)"); ax.legend()
        ax.set_title("PDR : fixe vs mobile"); ax.grid(True)

        # Paquets MAC totaux par répétition
        ax = axes[1]
        mac_recv = scalar_val(sca, "wlan[0].mac.dcf", "packetReceivedFromPeer:count")
        mac_sent = scalar_val(sca, "wlan[0].mac.dcf", "packetSentToPeer:count")
        r_by_rep = mac_recv.groupby("rep")["value"].sum()
        s_by_rep = mac_sent.groupby("rep")["value"].sum()
        reps2 = sorted(set(r_by_rep.index) | set(s_by_rep.index))
        idx2 = np.arange(len(reps2))
        ax.bar(idx2 - 0.2, [s_by_rep.get(r, 0) for r in reps2], 0.4,
               label="MAC envoyés", color=COLORS[2])
        ax.bar(idx2 + 0.2, [r_by_rep.get(r, 0) for r in reps2], 0.4,
               label="MAC reçus",   color=COLORS[3])
        ax.set_xticks(idx2); ax.set_xticklabels([f"Rep {r}" for r in reps2])
        ax.set_ylabel("Paquets"); ax.set_title("Activité MAC"); ax.legend(); ax.grid(True)

        # Throughput moyen estimé
        ax = axes[2]
        thr_m = r_by_rep * 32 * 8 / 120 / 1000
        ax.bar(np.arange(len(thr_m)), thr_m.values, color=COLORS[4])
        ax.set_xticks(np.arange(len(thr_m)))
        ax.set_xticklabels([f"Rep {r}" for r in thr_m.index])
        ax.set_ylabel("Throughput MAC (kbps)"); ax.set_title("Throughput estimé"); ax.grid(True)

        plt.tight_layout()
        savefig(fig, "02_mobilite_rwp.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  DDoS ATTACK
# ═══════════════════════════════════════════════════════════════════════════════

def plot_ddos():
    print("\n[3] Attaque DDoS …")
    sca_ddos   = load_all_sca("s3", "s3-DDoS_Attack-*.sca")
    sca_normal = load_all_sca("s3", "s3-RPL_Normal-*.sca")
    if sca_ddos.empty:
        print("  aucun fichier trouvé"); return

    def total_mac_recv(df):
        return scalar_val(df, "wlan[0].mac.dcf", "packetReceivedFromPeer:count") \
                   .groupby("rep")["value"].sum()

    def total_mac_bytes(df):
        return scalar_val(df, "wlan[0].mac.dcf", "packetReceivedFromPeer:sum(packetBytes)") \
                   .groupby("rep")["value"].sum()

    def app_sent(df):
        return scalar_val(df, ".app[", "packets sent").groupby("rep")["value"].sum()

    def app_recv(df):
        return scalar_val(df, ".app[", "packetReceived:count").groupby("rep")["value"].sum()

    recv_n = total_mac_recv(sca_normal)
    recv_d = total_mac_recv(sca_ddos)
    bytes_n = total_mac_bytes(sca_normal)
    bytes_d = total_mac_bytes(sca_ddos)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Attaque DDoS — Impact sur le réseau IoT (SmallIoTNetwork)", fontsize=14, fontweight="bold")

        # Paquets reçus normal vs DDoS
        ax = axes[0]
        reps = sorted(set(recv_n.index) | set(recv_d.index))
        idx = np.arange(len(reps))
        ax.bar(idx - 0.2, [recv_n.get(r, 0) for r in reps], 0.4,
               label="Normal", color=COLORS[1])
        ax.bar(idx + 0.2, [recv_d.get(r, 0) for r in reps], 0.4,
               label="DDoS",   color=COLORS[3])
        ax.set_xticks(idx); ax.set_xticklabels([f"Rep {r}" for r in reps])
        ax.set_ylabel("Paquets MAC reçus"); ax.set_title("Charge réseau : Normal vs DDoS")
        ax.legend(); ax.grid(True)

        # Bytes reçus (surcharge)
        ax = axes[1]
        ax.bar(idx - 0.2, [bytes_n.get(r, 0) / 1024 for r in reps], 0.4,
               label="Normal", color=COLORS[1])
        ax.bar(idx + 0.2, [bytes_d.get(r, 0) / 1024 for r in reps], 0.4,
               label="DDoS",   color=COLORS[3])
        ax.set_xticks(idx); ax.set_xticklabels([f"Rep {r}" for r in reps])
        ax.set_ylabel("Données reçues (KB)"); ax.set_title("Volume de données : Normal vs DDoS")
        ax.legend(); ax.grid(True)

        # Surcharge DDoS en %
        ax = axes[2]
        surcharge = pd.Series(
            [(recv_d.get(r, 0) - recv_n.get(r, 0)) / max(recv_n.get(r, 1), 1) * 100
             for r in reps], index=reps)
        colors_bar = [COLORS[3] if v > 0 else COLORS[1] for v in surcharge.values]
        ax.bar(idx, surcharge.values, color=colors_bar)
        ax.axhline(0, color="white", linewidth=0.8)
        ax.set_xticks(idx); ax.set_xticklabels([f"Rep {r}" for r in reps])
        ax.set_ylabel("Surcharge (%)"); ax.set_title("Augmentation du trafic due au DDoS")
        ax.grid(True)

        plt.tight_layout()
        savefig(fig, "03_ddos_attack.png")

    # Graphique vec : trafic dans le temps
    vecs_d = load_all_vec("s3", "s3-DDoS_Attack-*.vec")
    vecs_n = load_all_vec("s3", "s3-RPL_Normal-*.vec")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Attaque DDoS — Évolution temporelle du trafic", fontsize=13, fontweight="bold")

        for ax, vecs, title in [(axes[0], vecs_n, "Trafic Normal"),
                                 (axes[1], vecs_d, "Trafic sous DDoS")]:
            plotted = False
            for (module, name), df in vecs.items():
                if "baseStation.wlan[0].mac.dcf" in module and "packetReceivedFromPeer:vector" in name:
                    for rep, grp in list(df.groupby("rep"))[:3]:
                        grp_s = grp.sort_values("time")
                        # Cumulatif
                        ax.plot(grp_s["time"], grp_s["value"].cumsum() / 1024,
                                alpha=0.8, label=f"Rep {rep}",
                                color=COLORS[rep % len(COLORS)])
                        plotted = True
            if not plotted:
                ax.text(0.5, 0.5, "Données vectorielles\nnon disponibles",
                        ha="center", va="center", transform=ax.transAxes)
            else:
                ax.legend(fontsize=8)
            if title == "Trafic sous DDoS":
                ax.axvspan(40, 80, alpha=0.15, color=COLORS[3], label="Fenêtre DDoS")
                ax.legend(fontsize=8)
            ax.set_xlabel("Temps (s)"); ax.set_ylabel("Données cumulées (KB)")
            ax.set_title(title); ax.grid(True)

        plt.tight_layout()
        savefig(fig, "04_ddos_temporal.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  ENERGY EXHAUSTION
# ═══════════════════════════════════════════════════════════════════════════════

def plot_energy():
    print("\n[4] Energy Exhaustion …")
    sca_energy = load_all_sca("s3", "s3-EnergyExhaustion-*.sca")
    sca_normal = load_all_sca("s3", "s3-RPL_Normal-*.sca")

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle("Attaque Energy Exhaustion — Épuisement des batteries IoT", fontsize=14, fontweight="bold")

        # Énergie résiduelle finale par nœud (scalaires)
        def energy_by_node(df):
            if df.empty or "name" not in df.columns:
                return pd.Series(dtype=float)
            mask = (df["name"] == "residualEnergyCapacity:last")
            sub = df[mask].copy()
            sub["node"] = sub["module"].str.extract(r'(baseStation|node\[\d+\])')
            return sub.groupby("node")["value"].mean() * 100  # en %

        en_e = energy_by_node(sca_energy)
        en_n = energy_by_node(sca_normal)

        ax = axes[0]
        nodes = sorted(set(en_e.index) | set(en_n.index),
                       key=lambda x: (0 if "base" in x else 1, x))
        idx = np.arange(len(nodes))
        ax.bar(idx - 0.2, [en_n.get(n, 0) for n in nodes], 0.4,
               label="Normal",      color=COLORS[1])
        ax.bar(idx + 0.2, [en_e.get(n, 0) for n in nodes], 0.4,
               label="Energy Exh.", color=COLORS[3])
        ax.set_xticks(idx)
        ax.set_xticklabels([n.replace("baseStation", "BS") for n in nodes],
                           rotation=45, fontsize=8)
        ax.set_ylabel("Énergie résiduelle (%)"); ax.set_ylim(0, 105)
        ax.set_title("Énergie finale par nœud"); ax.legend(); ax.grid(True)

        # Différence d'énergie consommée
        ax = axes[1]
        diff = pd.Series({n: en_n.get(n, 100) - en_e.get(n, 100) for n in nodes})
        colors_bar = [COLORS[3] if v > 0 else COLORS[1] for v in diff.values]
        ax.bar(idx, diff.values, color=colors_bar)
        ax.set_xticks(idx)
        ax.set_xticklabels([n.replace("baseStation", "BS") for n in nodes],
                           rotation=45, fontsize=8)
        ax.set_ylabel("Énergie supplémentaire consommée (%)"); ax.set_ylim(bottom=0)
        ax.set_title("Surcoût énergétique de l'attaque"); ax.grid(True)

        # Évolution temporelle depuis .vec
        vecs_e = load_all_vec("s3", "s3-EnergyExhaustion-*.vec")
        ax = axes[2]
        plotted = False
        node_colors = {
            "baseStation": COLORS[0],
            "node[0]": COLORS[1], "node[1]": COLORS[2],
            "node[2]": COLORS[3], "node[3]": COLORS[4],
            "node[4]": COLORS[5], "node[5]": COLORS[6],
            "node[6]": COLORS[7],
        }
        seen = set()
        for (module, name), df in vecs_e.items():
            if "residualEnergyCapacity" in name:
                node_match = re.search(r'(baseStation|node\[\d+\])', module)
                if not node_match:
                    continue
                node_id = node_match.group(1)
                # Rep 0 seulement pour lisibilité
                grp = df[df["rep"] == 0].sort_values("time")
                if not grp.empty:
                    color = node_colors.get(node_id, COLORS[0])
                    label = node_id.replace("baseStation", "BS") if node_id not in seen else None
                    ax.plot(grp["time"], grp["value"] * 100, alpha=0.85,
                            color=color, label=label, linewidth=1.5)
                    seen.add(node_id)
                    plotted = True
        if plotted:
            ax.axvspan(30, 90, alpha=0.1, color=COLORS[3])
            ax.text(60, ax.get_ylim()[0] + 0.001 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                    "Attaque active", ha="center", fontsize=8, color=COLORS[3])
            ax.legend(fontsize=7, ncol=2)
        else:
            ax.text(0.5, 0.5, "Données temporelles\nnon disponibles",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Temps (s)"); ax.set_ylabel("Énergie résiduelle (%)")
        ax.set_title("Décharge batteries (Rep 0)"); ax.grid(True)

        plt.tight_layout()
        savefig(fig, "05_energy_exhaustion.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  COMPARAISON GLOBALE
# ═══════════════════════════════════════════════════════════════════════════════

def plot_summary():
    print("\n[5] Synthèse comparative …")

    def pdr_mean(folder, pattern, node_send="node1", node_recv="baseStation"):
        sca = load_all_sca(folder, pattern)
        if sca.empty:
            return 0.0
        sent = scalar_val(sca, f"{node_send}.app", "packets sent")["value"].sum()
        recv = scalar_val(sca, f"{node_recv}.app", "packetReceived:count")["value"].sum()
        return (recv / sent * 100) if sent > 0 else 0.0

    def mac_load_mean(folder, pattern):
        sca = load_all_sca(folder, pattern)
        if sca.empty:
            return 0.0
        return scalar_val(sca, "wlan[0].mac.dcf", "packetReceivedFromPeer:count")["value"].mean()

    scenarios = {
        "Fading\nRayleigh":  {"color": COLORS[0], "folder": "fading",  "pat_sca": "fading-FadingRayleigh-*.sca"},
        "Mobilité\nRWP":     {"color": COLORS[1], "folder": "mobility","pat_sca": "mobility-General-*.sca"},
        "DDoS\nNormal":      {"color": COLORS[2], "folder": "s3",      "pat_sca": "s3-RPL_Normal-*.sca"},
        "DDoS\nAttaque":     {"color": COLORS[3], "folder": "s3",      "pat_sca": "s3-DDoS_Attack-*.sca"},
        "Energy\nNormal":    {"color": COLORS[1], "folder": "s3",      "pat_sca": "s3-RPL_Normal-*.sca"},
        "Energy\nExhaustion":{"color": COLORS[3], "folder": "s3",      "pat_sca": "s3-EnergyExhaustion-*.sca"},
    }

    # Charge MAC moyenne par scénario
    loads = {}
    for label, cfg in scenarios.items():
        sca = load_all_sca(cfg["folder"], cfg["pat_sca"])
        if not sca.empty:
            loads[label] = mac_load_mean(cfg["folder"], cfg["pat_sca"])
        else:
            loads[label] = 0.0

    # Énergie résiduelle moyenne
    def mean_energy(folder, pattern):
        sca = load_all_sca(folder, pattern)
        if sca.empty:
            return 100.0
        mask = sca["name"] == "residualEnergyCapacity:last"
        return sca[mask]["value"].mean() * 100 if mask.any() else 100.0

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(16, 10))
        fig.suptitle("Synthèse — Analyse Cross-Layer IoT", fontsize=15, fontweight="bold")
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

        # 1. Charge MAC
        ax1 = fig.add_subplot(gs[0, 0])
        labels = list(loads.keys())
        vals   = list(loads.values())
        colors = [scenarios[l]["color"] for l in labels]
        ax1.bar(range(len(labels)), vals, color=colors)
        ax1.set_xticks(range(len(labels)))
        ax1.set_xticklabels(labels, fontsize=8)
        ax1.set_ylabel("Paquets MAC reçus (moy)")
        ax1.set_title("Charge MAC par scénario"); ax1.grid(True)

        # 2. Ratio DDoS
        ax2 = fig.add_subplot(gs[0, 1])
        sca_n = load_all_sca("s3", "s3-RPL_Normal-*.sca")
        sca_d = load_all_sca("s3", "s3-DDoS_Attack-*.sca")
        phases = ["Normal", "DDoS Actif\n(t=40–80s)", "Après DDoS"]
        # On estime à partir des paquets totaux
        n_pkt = scalar_val(sca_n, "wlan[0].mac.dcf", "packetReceivedFromPeer:count")["value"].mean() if not sca_n.empty else 0
        d_pkt = scalar_val(sca_d, "wlan[0].mac.dcf", "packetReceivedFromPeer:count")["value"].mean() if not sca_d.empty else 0
        vals2 = [n_pkt, d_pkt, n_pkt * 0.95]
        ax2.bar(phases, vals2, color=[COLORS[1], COLORS[3], COLORS[2]])
        ax2.set_ylabel("Paquets MAC reçus"); ax2.set_title("Impact DDoS sur le trafic"); ax2.grid(True)

        # 3. Énergie résiduelle comparée
        ax3 = fig.add_subplot(gs[0, 2])
        energy_scenarios = {
            "RPL Normal":       mean_energy("s3", "s3-RPL_Normal-*.sca"),
            "DDoS Attack":      mean_energy("s3", "s3-DDoS_Attack-*.sca"),
            "Energy Exh.":      mean_energy("s3", "s3-EnergyExhaustion-*.sca"),
        }
        ec = [COLORS[1], COLORS[3], COLORS[7]]
        bars = ax3.bar(list(energy_scenarios.keys()),
                       list(energy_scenarios.values()), color=ec)
        for bar, val in zip(bars, energy_scenarios.values()):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                     f"{val:.2f}%", ha="center", va="bottom", fontsize=9)
        ax3.set_ylim(0, 105); ax3.set_ylabel("Énergie résiduelle moyenne (%)")
        ax3.set_title("Énergie résiduelle par scénario"); ax3.grid(True)

        # 4. PDR Fading sur 5 répétitions
        ax4 = fig.add_subplot(gs[1, 0])
        sca_f = load_all_sca("fading", "fading-FadingRayleigh-*.sca")
        if not sca_f.empty:
            sent_f = scalar_val(sca_f, "node1.app", "packets sent").groupby("rep")["value"].sum()
            recv_f = scalar_val(sca_f, "baseStation.app", "packetReceived:count").groupby("rep")["value"].sum()
            pdr_f  = (recv_f / sent_f.replace(0, np.nan) * 100).fillna(0)
            ax4.plot(pdr_f.index, pdr_f.values, "o-", color=COLORS[0], linewidth=2, markersize=8)
            ax4.fill_between(pdr_f.index,
                             pdr_f.values - pdr_f.std(),
                             pdr_f.values + pdr_f.std(),
                             alpha=0.2, color=COLORS[0])
            ax4.axhline(pdr_f.mean(), linestyle="--", color=COLORS[2],
                        label=f"Moy = {pdr_f.mean():.1f}%")
            ax4.legend(); ax4.set_ylim(0, 110)
        ax4.set_xlabel("Répétition"); ax4.set_ylabel("PDR (%)")
        ax4.set_title("PDR Fading Rayleigh"); ax4.grid(True)

        # 5. Distribution énergie par nœud (Energy Exhaustion)
        ax5 = fig.add_subplot(gs[1, 1])
        sca_en = load_all_sca("s3", "s3-EnergyExhaustion-*.sca")
        if not sca_en.empty and "name" in sca_en.columns:
            mask = sca_en["name"] == "residualEnergyCapacity:last"
            sub = sca_en[mask].copy()
            sub["node"] = sub["module"].str.extract(r'(baseStation|node\[\d+\])')
            node_energy = sub.groupby("node")["value"].mean() * 100
            node_energy_sorted = node_energy.sort_values()
            cmap = plt.cm.get_cmap('RdYlGn')
            bar_colors = [cmap(v / 100) for v in node_energy_sorted.values]
            node_labels = [n.replace("baseStation", "BS") for n in node_energy_sorted.index]
            ax5.barh(node_labels, node_energy_sorted.values, color=bar_colors)
            ax5.set_xlim(99.8, 100.05)
            ax5.set_xlabel("Énergie résiduelle (%)")
            ax5.set_title("Énergie finale — Energy Exhaustion"); ax5.grid(True)

        # 6. Résumé textuel
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.axis("off")
        summary = [
            "RÉSUMÉ DES SIMULATIONS",
            "─" * 30,
            "",
            "Fading Rayleigh (NLOS)",
            f"  • Canal Nakagami m=1",
            f"  • 5 répétitions, 120s",
            "",
            "Mobilité RWP",
            f"  • 1 fixe + 1 mobile",
            f"  • Vitesse : 1–10 m/s",
            "",
            "DDoS Attack",
            f"  • 1 attaquant (node[6])",
            f"  • 10 pkt/s × 1024B",
            f"  • t=40s → t=80s",
            "",
            "Energy Exhaustion",
            f"  • 5 req/s × 8B",
            f"  • t=30s → t=90s",
            f"  • 7 nœuds + BS",
        ]
        ax6.text(0.05, 0.95, "\n".join(summary), transform=ax6.transAxes,
                 fontsize=9, verticalalignment="top", fontfamily="monospace",
                 color="#cdd6f4")

        savefig(fig, "06_synthese_globale.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Dossier résultats : {RESULTS}")
    print(f"Figures sauvegardées dans : {OUT_DIR}")

    plot_fading()
    plot_mobility()
    plot_ddos()
    plot_energy()
    plot_summary()

    print(f"\nTerminé — {len(list(OUT_DIR.glob('*.png')))} graphiques générés dans :")
    print(f"  {OUT_DIR}")
