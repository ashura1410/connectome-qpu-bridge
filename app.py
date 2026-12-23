import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error

st.set_page_config(
    page_title="Connectome-QPU Bridge",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #060913; color: #e2e8f0; }
      [data-testid="stSidebar"] { background-color: #0b1021; border-right: 1px solid #1e293b; }
      h1, h2, h3 { color: #38bdf8; font-family: 'Inter', sans-serif; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def generate_connectome(num_nodes: int, connectivity: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    k = max(2, int(num_nodes * connectivity))
    if k % 2 == 1:
        k += 1
    k = min(k, num_nodes - 1)
    G = nx.watts_strogatz_graph(n=num_nodes, k=k, p=0.25, seed=seed)
    weights = rng.uniform(0.15, 0.95, size=len(G.edges()))
    for idx, (u, v) in enumerate(G.edges()):
        G[u][v]["weight"] = float(weights[idx])
    pos_3d = nx.spring_layout(G, dim=3, seed=seed)
    return G, pos_3d


def simulate_lif_spiking(G: nx.Graph, steps: int, drive_current: float, hebbian_lr: float):
    n = G.number_of_nodes()
    adj = nx.to_numpy_array(G, weight="weight")
    v_mem = np.zeros(n)
    v_thresh = 1.0
    tau_m = 10.0
    dt = 1.0
    spike_history = np.zeros((steps, n))
    mean_weights = []

    for t in range(steps):
        prev_spikes = spike_history[t - 1] if t > 0 else np.zeros(n)
        dv = (-v_mem + drive_current + 0.65 * (adj @ prev_spikes)) * (dt / tau_m)
        v_mem += dv
        spikes = (v_mem >= v_thresh).astype(float)
        spike_history[t] = spikes
        v_mem[spikes > 0] = 0.0

        co_activation = np.outer(spikes, spikes)
        adj = np.clip(adj + hebbian_lr * co_activation * (adj > 0), 0.05, 1.5)
        pos_weights = adj[adj > 0]
        mean_weights.append(float(np.mean(pos_weights)) if len(pos_weights) else 0.0)

    return spike_history, adj, np.array(mean_weights)


def evaluate_quantum_state_fidelity(spike_rates: np.ndarray, temp_mk: float, gate_time_ns: float):
    n_qubits = min(6, len(spike_rates))
    angles = np.clip(spike_rates[:n_qubits] * np.pi, 0.05, np.pi)
    qc = QuantumCircuit(n_qubits)
    for q in range(n_qubits):
        qc.ry(float(angles[q]), q)
    for q in range(n_qubits - 1):
        qc.cx(q, q + 1)
    for q in range(n_qubits):
        qc.rz(float(angles[q] * 0.5), q)

    ideal_sv = Statevector.from_instruction(qc)

    thermal_factor = max(0.05, 15.0 / temp_mk)
    t1_ns = 120_000.0 * thermal_factor
    t2_ns = min(85_000.0 * thermal_factor, 2.0 * t1_ns)

    err_1q = thermal_relaxation_error(t1_ns, t2_ns, gate_time_ns)
    err_2q_single = thermal_relaxation_error(t1_ns, t2_ns, gate_time_ns * 4.0)
    err_2q = err_2q_single.tensor(err_2q_single)

    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(err_1q, ["ry", "rz"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["cx"])

    noisy_dm = DensityMatrix.from_instruction(qc).evolve(noise_model)
    fidelity = float(state_fidelity(ideal_sv, noisy_dm))
    eigvals = np.clip(np.linalg.eigvalsh(noisy_dm.data).real, 1e-12, 1.0)
    entropy = float(-np.sum(eigvals * np.log2(eigvals)))
    return fidelity, entropy, qc


def simulate_cloud_shards(num_shards: int, latency_ms: float, packet_loss_pct: float, total_synapses: int):
    regions = [
        "us-east-1 (N. Virginia)",
        "eu-central-1 (Frankfurt)",
        "ap-south-1 (Mumbai)",
        "ap-northeast-1 (Tokyo)",
        "us-west-2 (Oregon)",
        "sa-east-1 (Sao Paulo)",
    ]
    rng = np.random.default_rng(108)
    rows = []
    for i in range(num_shards):
        eff_latency = max(4.0, latency_ms + float(rng.normal(0, latency_ms * 0.12)))
        drift_pct = (eff_latency * 0.018) + (packet_loss_pct * 1.45)
        status = "OPTIMAL" if drift_pct < 2.5 else ("DEGRADED" if drift_pct < 5.0 else "DESYNC RISK")
        rows.append(
            {
                "Shard ID": f"SHARD-0{i + 1}",
                "Cloud Region": regions[i % len(regions)],
                "Synapses": total_synapses // num_shards,
                "Latency (ms)": round(eff_latency, 2),
                "Drift (%)": round(drift_pct, 3),
                "Status": status,
            }
        )
    return pd.DataFrame(rows)


with st.sidebar:
    st.title("System Parameters")
    num_neurons = st.slider("Connectome Neurons", 24, 96, 48, step=8)
    connectivity = st.slider("Synaptic Density", 0.10, 0.40, 0.20, step=0.05)
    drive_current = st.slider("Drive Current (nA)", 0.8, 2.2, 1.35, step=0.05)
    hebbian_lr = st.slider("Hebbian LR", 0.001, 0.020, 0.005, step=0.001, format="%.3f")
    st.divider()
    temp_mk = st.slider("Cryostat Temp (mK)", 10, 120, 15, step=5)
    gate_time_ns = st.slider("Gate Time (ns)", 20, 150, 45, step=5)
    st.divider()
    num_shards = st.slider("Cloud Shards", 2, 6, 4)
    base_latency = st.slider("Latency (ms)", 10, 180, 38, step=5)
    packet_loss = st.slider("Packet Loss (%)", 0.0, 3.0, 0.2, step=0.1)

G, pos_3d = generate_connectome(num_neurons, connectivity)
spikes, _, weight_traj = simulate_lif_spiking(G, steps=120, drive_current=drive_current, hebbian_lr=hebbian_lr)
spike_rates = np.mean(spikes, axis=0)
fidelity, vn_entropy, qc = evaluate_quantum_state_fidelity(spike_rates, temp_mk, gate_time_ns)
shard_df = simulate_cloud_shards(num_shards, base_latency, packet_loss, G.number_of_edges())

st.title("Connectome-QPU Bridge")
st.caption("LIF connectome dynamics, Qiskit thermal-relaxation fidelity, and multi-region shard drift telemetry.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Mean Firing Rate", f"{np.mean(spike_rates) * 1000:.1f} Hz", f"{G.number_of_edges()} edges")
k2.metric("State Fidelity", f"{fidelity * 100:.2f}%", f"{temp_mk} mK")
k3.metric("Von Neumann Entropy", f"{vn_entropy:.3f} bits")
k4.metric("Max Cloud Drift", f"{shard_df['Drift (%)'].max():.2f}%", f"{num_shards} shards")

col_3d, col_charts = st.columns([1.35, 1.0])
with col_3d:
    st.subheader("3D Connectome-to-QPU Topology")
    edge_x, edge_y, edge_z = [], [], []
    for u, v in G.edges():
        x0, y0, z0 = pos_3d[u]
        x1, y1, z1 = pos_3d[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])

    node_x = [pos_3d[n][0] for n in G.nodes()]
    node_y = [pos_3d[n][1] for n in G.nodes()]
    node_z = [pos_3d[n][2] for n in G.nodes()]

    n_q = min(6, len(node_x))
    qpu_x = np.linspace(-0.6, 0.6, n_q)
    qpu_y = np.zeros(n_q)
    qpu_z = np.full(n_q, 1.45)

    bridge_x, bridge_y, bridge_z = [], [], []
    for q_idx in range(n_q):
        bridge_x.extend([node_x[q_idx], qpu_x[q_idx], None])
        bridge_y.extend([node_y[q_idx], qpu_y[q_idx], None])
        bridge_z.extend([node_z[q_idx], qpu_z[q_idx], None])

    fig_3d = go.Figure()
    fig_3d.add_trace(go.Scatter3d(x=edge_x, y=edge_y, z=edge_z, mode="lines", line=dict(color="rgba(0,245,212,0.22)", width=2), name="Synapses"))
    fig_3d.add_trace(go.Scatter3d(x=bridge_x, y=bridge_y, z=bridge_z, mode="lines", line=dict(color="#f72585", width=3, dash="dash"), name="QPU Projection"))
    fig_3d.add_trace(
        go.Scatter3d(
            x=node_x,
            y=node_y,
            z=node_z,
            mode="markers",
            marker=dict(size=6 + spike_rates * 18, color=spike_rates, colorscale="Turbo", colorbar=dict(title="Rate")),
            name="LIF Neurons",
        )
    )
    fig_3d.add_trace(
        go.Scatter3d(
            x=qpu_x,
            y=qpu_y,
            z=qpu_z,
            mode="markers+text",
            marker=dict(size=10, color="#f72585", symbol="diamond"),
            text=[f"Q{i}" for i in range(n_q)],
            textposition="top center",
            name="QPU Qubits",
        )
    )
    fig_3d.update_layout(template="plotly_dark", height=520, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_3d, width="stretch")

with col_charts:
    st.subheader("Hebbian Weight Consolidation")
    fig_h = go.Figure(go.Scatter(y=weight_traj, mode="lines", line=dict(color="#00f5d4", width=2.5), fill="tozeroy"))
    fig_h.update_layout(template="plotly_dark", height=240, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_h, width="stretch")

    st.subheader("Thermal Decoherence Curve")
    temps = np.linspace(10, 150, 20)
    fids = [evaluate_quantum_state_fidelity(spike_rates, float(t), gate_time_ns)[0] * 100 for t in temps]
    fig_f = go.Figure(go.Scatter(x=temps, y=fids, mode="lines+markers", line=dict(color="#f72585", width=2.5)))
    fig_f.add_vline(x=temp_mk, line_dash="dash", line_color="#00f5d4")
    fig_f.update_layout(template="plotly_dark", height=240, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_f, width="stretch")

st.divider()
c_tbl, c_qc = st.columns([1.4, 1.0])
with c_tbl:
    st.subheader("Cloud Shard Synchronization")
    st.dataframe(shard_df, width="stretch", hide_index=True)
with c_qc:
    st.subheader("Encoding Circuit")
    st.code(qc.draw(output="text"), language="text")
