"""FloodGuard AI: local dashboard for the group's trained flood controllers."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from flood_env import FloodSim
from controllers import CONTROLLERS, load_controller

MODES = {0: 'Off', 1: 'Low · discharge', 2: 'High · discharge',
         3: 'Low · tank', 4: 'High · tank'}
COLORS = dict(zip(CONTROLLERS, ['#64748b', '#a16a34', '#2563eb', '#db654d', '#15966c']))


def simulate(name, settings, seed):
    """Run one fresh environment with actual inference; retain initial state for replay."""
    env = FloodSim(**settings)
    try:
        obs, info = env.reset(seed=seed)
        policy = load_controller(name, env, seed=seed)
        limits = {'safe': float(env.safe_h), 'failure': float(env.water_h),
                  'tank': float(env.tankcap), 'purity': float(env.safe_p),
                  'duration': float(env.episode_hours), 'dt': float(env.dt)}
        rows = []
        total_reward = 0.0

        def snapshot(info, reward, action=None, terminated=False):
            row = {'time': float(info['time_hours']), 'water': float(info['water_level_m']),
                   'rainfall': float(info['rainfall']), 'tank': float(info['tank_volume_m3']),
                   'purity': float(info['tank_purity']), 'energy': float(info['total_energy_kwh']),
                   'reward': float(reward), 'cumulative_reward': float(total_reward),
                   'action': action, 'flood_failure': bool(terminated)}
            for i, mode in enumerate(env.pump_state):
                row[f'pump{i+1}'] = int(mode)
            return row

        rows.append(snapshot(info, 0.0))
        terminated = truncated = False
        for _ in range(env.max_steps):
            action = int(policy(obs, env))
            if not env.action_space.contains(action):
                raise ValueError(f'{name} returned invalid action {action}')
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            rows.append(snapshot(info, reward, action, terminated))
            if terminated or truncated:
                break
        df = pd.DataFrame(rows)
        return {'model': name, 'data': df, 'limits': limits, 'settings': dict(settings),
                'seed': seed, 'failed': bool(terminated), 'completed': bool(truncated)}
    finally:
        env.close()


def summary(run):
    df, lim = run['data'], run['limits']
    last = df.iloc[-1]
    steps = df.iloc[1:]
    return {'Controller': run['model'], 'Duration (h)': round(float(last.time), 2),
            'Reward': round(float(last.cumulative_reward), 2),
            'Energy (kWh)': round(float(last.energy), 2),
            'Peak water (m)': round(float(df.water.max()), 3),
            'Mean water (m)': round(float(steps.water.mean()), 3),
            'Unsafe time (h)': round(float((steps.water >= lim['safe']).sum() * lim['dt']), 2),
            'Tank (m³)': round(float(last.tank), 2),
            'Tank purity (%)': round(float(last.purity), 2) if last.tank > 0 else None,
            'Flood failure': 'Yes' if run['failed'] else 'No'}


def scenario_text(run):
    s = run['settings']
    enabled = [label for key, label in [('sensor_noise','sensor noise'), ('pump_failures','pump failures'),
                ('power_outages','power outages'), ('maintenance','maintenance')] if s[key]]
    return (f"{'Random' if s['random_rain'] else 'Predefined'} rainfall | "
            f"Background rain: {s['intensity']:.1f} mm/h | Seed: {run['seed']} | "
            f"Enabled: {', '.join(enabled) or 'none'}")


def trend(runs, field, ylabel, cursor=None, threshold=None):
    fig = go.Figure()
    for run in runs:
        df = run['data']
        fig.add_scatter(x=df.time, y=df[field], name=run['model'], mode='lines',
                        line=dict(color=COLORS[run['model']], width=2))
    if threshold is not None:
        fig.add_hline(y=threshold, line_dash='dash', line_color='#d97706',
                      annotation_text='Safe water limit')
    if cursor is not None:
        fig.add_vline(x=cursor, line_dash='dot', line_color='#64748b')
    fig.update_layout(height=300, margin=dict(l=15,r=20,t=25,b=15),
                      xaxis_title='Simulated time (hours)', yaxis_title=ylabel,
                      legend=dict(orientation='h', y=1.12), hovermode='x unified')
    fig.update_xaxes(range=[0, runs[0]['limits']['duration']])
    return fig


def water_diagram(row, lim):
    """Presentation schematic of water levels and commanded routes."""
    fig = go.Figure()
    bg, panel, border, text = '#101e30', '#192d44', '#53718e', '#e5edf7'
    muted, blue, green, amber = '#9eb2c9', '#38a8f2', '#32c6a6', '#f6b64c'

    def shape(kind,x0,y0,x1,y1,fill,line=border,width=1.5):
        fig.add_shape(type=kind,x0=x0,y0=y0,x1=x1,y1=y1,
                      fillcolor=fill,line=dict(color=line,width=width))
    def label(x,y,value,color=text,size=13):
        fig.add_annotation(x=x,y=y,text=value,showarrow=False,font=dict(color=color,size=size))
    def pipe(x0,y0,x1,y1,color,width=3,dash='solid'):
        fig.add_shape(type='line',x0=x0,y0=y0,x1=x1,y1=y1,
                      line=dict(color=color,width=width,dash=dash))
    depth=float(row.water)
    frac=float(np.clip(depth/lim['failure'],0,1))
    tank_frac=float(np.clip(row.tank/lim['tank'],0,1))
    # Flood chamber and stored water chamber, each with its own scale.
    for x0,x1 in [(0.55,3.35),(7.8,10.15)]:
        shape('rect',x0,1,x1,5,panel)
        for y in (2,3,4):
            pipe(x0+.07,y,x1-.07,y,'#29425a',1,'dot')
    if frac>0:
        shape('rect',.59,1.04,3.31,1.04+3.92*frac,blue,blue,0)
    if tank_frac>0:
        shape('rect',7.84,1.04,10.11,1.04+3.92*tank_frac,'#159baf','#159baf',0)
    safe_y=1+4*lim['safe']/lim['failure']
    pipe(.55,safe_y,3.35,safe_y,amber,2,'dash')
    label(1.95,5.36,'<b>FLOOD AREA</b>',text,13)
    label(1.95,.66,f'<b>{depth:.3f} m</b> / {lim["failure"]:.1f} m',text,13)
    label(1.95,safe_y+.19,f'Safe limit {lim["safe"]:.1f} m',amber,10)
    label(8.97,5.36,'<b>STORAGE TANK</b>',text,13)
    label(8.97,.66,f'<b>{row.tank:.0f} m³</b> / {lim["tank"]:.0f} m³',text,13)
    label(8.97,.33,f'{tank_frac:.0%} filled',muted,10)
    label(5.95,5.66,'OUTSIDE DISCHARGE ↑',blue,11)
    # Only illuminate commanded routes; not a measurement of pump flow.
    for i in range(4):
        y=4.65-i*1.03
        mode=int(row[f'pump{i+1}'])
        color=muted if mode==0 else green if mode>=3 else blue
        pipe(3.35,y,4.15,y,color if mode else border,3)
        shape('circle',4.15,y-.27,4.90,y+.27,panel,color,2)
        label(4.525,y,f'<b>P{i+1}</b>',color,12)
        if mode in (1,2):
            pipe(4.90,y,5.95,y,color,3)
            pipe(5.95,y,5.95,5.40,color,3)
        elif mode in (3,4):
            pipe(4.90,y,7.80,y,color,3)
        else:
            pipe(4.90,y,5.20,y,border,2)
        label(4.525,y-.43,'OFF' if mode==0 else 'LOW' if mode in (1,3) else 'HIGH',color,10)
    fig.update_layout(height=350,margin=dict(l=8,r=8,t=8,b=8),
        xaxis=dict(range=[0,10.7],visible=False,fixedrange=True),
        yaxis=dict(range=[0,6.05],visible=False,fixedrange=True),
        plot_bgcolor=bg,paper_bgcolor=bg,showlegend=False)
    return fig


st.set_page_config(page_title='FloodGuard AI', page_icon='🌊', layout='wide')
st.title('FloodGuard AI')
st.caption('Intelligent flood management simulator · Group 3 · Academic simulation, not a real flood warning system')
st.markdown('Compare learned pump-control strategies under the same simulated rainfall conditions.')

with st.sidebar:
    st.header('Simulation settings')
    with st.form('simulation_settings'):
        controller = st.selectbox('Controller', CONTROLLERS, index=2)
        rain = st.selectbox('Rainfall profile', ['Predefined storms', 'Random storms'])
        intensity = st.slider('Additional rainfall (mm/h)', 0, 30, 0)
        seed = int(st.number_input('Random seed', min_value=0, max_value=2147483647, value=42, step=1))
        noise = st.checkbox('Sensor noise', value=True)
        failures = st.checkbox('Pump failures')
        outages = st.checkbox('Power outages')
        maintenance = st.checkbox('Maintenance')
        run_one = st.form_submit_button('Run simulation', type='primary', use_container_width=True)
        run_all = st.form_submit_button('Compare all five controllers', use_container_width=True)
    st.caption('Models are loaded from your local models folder. No retraining is performed.')

settings = dict(random_rain=rain=='Random storms', intensity=float(intensity), sensor_noise=noise,
                pump_failures=failures, power_outages=outages, maintenance=maintenance)

if run_one or run_all:
    try:
        if run_all:
            new_runs = []
            progress = st.progress(0, text='Running controllers...')
            try:
                for i, name in enumerate(CONTROLLERS):
                    progress.progress(i/len(CONTROLLERS), text=f'Running {name}...')
                    new_runs.append(simulate(name, settings, seed))
                st.session_state['comparison'] = new_runs
                st.session_state['simulation'] = next(r for r in new_runs if r['model']==controller)
            finally:
                progress.empty()
        else:
            with st.spinner(f'Running {controller} inference...'):
                st.session_state['simulation'] = simulate(controller, settings, seed)
        st.session_state.pop('timeline', None)
        st.session_state['playing'] = False
        st.session_state['replay_cursor'] = 0
    except Exception as exc:
        st.error(f'Simulation could not run: {exc}')
        with st.expander('Technical details'):
            st.exception(exc)

sim_tab, compare_tab, training_tab = st.tabs(['Flood Simulation', 'Model Comparison', 'Training Results'])
with sim_tab:
    run = st.session_state.get('simulation')
    if run is None:
        st.info('Select a controller and click Run simulation in the sidebar to begin.')
    else:
        df, lim = run['data'], run['limits']
        st.subheader(f"{run['model']} simulation")
        st.caption(scenario_text(run))
        if not hasattr(st, 'fragment'):
            st.error('Automatic replay requires Streamlit 1.37 or newer. Upgrade Streamlit and restart.')
        else:
            @st.fragment(run_every=0.5 if st.session_state.get('playing', False) else None)
            def replay():
                last_idx = len(df)-1
                playing = st.session_state.get('playing', False)
                speeds = {'2 h/s': 12, '6 h/s': 36, '12 h/s': 72}
                if playing:
                    advance = speeds.get(st.session_state.get('playback_speed', '6 h/s'), 36)
                    next_idx = min(last_idx, int(st.session_state.get('replay_cursor', 0)) + advance)
                    st.session_state['replay_cursor'] = next_idx
                    if next_idx >= last_idx:
                        st.session_state['playing'] = False
                        st.rerun()
                st.markdown('**Simulation replay**')
                play, pause, reset, speed = st.columns([1,1,1,1.6])
                if play.button('▶ Play', disabled=playing, use_container_width=True, key='replay_play'):
                    if st.session_state.get('replay_cursor', 0) >= last_idx:
                        st.session_state['replay_cursor'] = 0
                    st.session_state['playing'] = True
                    st.rerun()
                if pause.button('⏸ Pause', disabled=not playing, use_container_width=True, key='replay_pause'):
                    st.session_state['playing'] = False
                    st.rerun()
                if reset.button('↺ Reset', use_container_width=True, key='replay_reset'):
                    st.session_state['playing'] = False
                    st.session_state['replay_cursor'] = 0
                    st.rerun()
                speed.selectbox('Simulated hours per second', list(speeds), index=1,
                                key='playback_speed', disabled=playing, label_visibility='collapsed')
                st.caption('Replay of actual model-generated data. Pause to scrub the timeline manually. Reset returns to the beginning without rerunning inference.')
                if last_idx > 0:
                    def scrub():
                        st.session_state['replay_cursor'] = st.session_state['timeline']
                    st.session_state['timeline'] = min(last_idx, int(st.session_state.get('replay_cursor', 0)))
                    idx = st.slider('Replay timeline (5-minute steps)', 0, last_idx,
                                    key='timeline', disabled=playing, on_change=scrub)
                else:
                    idx=0
                st.progress(float(idx/max(last_idx,1)), text=f'{df.iloc[idx].time:.2f} / {df.time.iloc[-1]:.2f} simulated hours')
                row = df.iloc[idx]
                status = 'Flood failure' if row.water >= lim['failure'] else 'Warning' if row.water >= lim['safe'] else 'Safe'
                a,b,c,d=st.columns(4)
                a.metric('Simulated time', f'{row.time:.2f} h')
                b.metric('Floodwater level', f'{row.water:.3f} m')
                c.metric('Rainfall', f'{row.rainfall:.1f} mm/h')
                d.metric('Cumulative energy', f'{row.energy:.2f} kWh')
                if status=='Flood failure': st.error('FLOOD FAILURE — water reached the failure threshold.')
                elif status=='Warning': st.warning('WARNING — water reached the safe-limit threshold.')
                else: st.success('SAFE — water level is below the safe limit.')
                left,right=st.columns([1.1,1])
                with left:
                    st.markdown('**Flood area and pump system**')
                    st.plotly_chart(water_diagram(row,lim),use_container_width=True,config={'displayModeBar':False},key='schematic')
                    st.caption('Blue: outside discharge · Green: storage tank · Grey: off. Colours show commanded modes, not measured flow; faults may prevent pumping.')
                    pcols=st.columns(4)
                    for i,col in enumerate(pcols):
                        col.markdown(f'**Pump {i+1}**')
                        mode=int(row[f'pump{i+1}'])
                        col.caption(('⚪ ' if mode==0 else '🟢 ' if mode>=3 else '🔵 ') + MODES[mode])
                    t,p=st.columns(2)
                    t.metric('Stored water',f'{row.tank:.1f} m³')
                    p.metric('Tank purity',f'{row.purity:.1f}%' if row.tank>0 else 'Empty tank')
                    st.progress(float(np.clip(row.tank/lim['tank'],0,1)),text='Tank capacity used')
                with right:
                    st.markdown('**Floodwater level over time**')
                    st.plotly_chart(trend([run],'water','Water level (m)',row.time,lim['safe']),use_container_width=True,key='water')
                    st.markdown('**Rainfall profile**')
                    st.plotly_chart(trend([run],'rainfall','Rainfall (mm/h)',row.time),use_container_width=True,key='rain')
            replay()
        st.subheader('Full simulation results')
        if run['failed']:
            st.error(f"Episode ended early after {df.time.iloc[-1]:.2f} simulated hours.")
        elif run['completed']:
            st.success(f"Completed {lim['duration']:.0f} simulated hours without flood failure.")
        else:
            st.warning('Episode ended without a reported time limit or flood failure.')
        st.dataframe(pd.DataFrame([summary(run)]),hide_index=True,use_container_width=True)
        st.plotly_chart(trend([run],'energy','Cumulative energy (kWh)'),use_container_width=True,key='energy')
        st.download_button('Download simulation CSV',df.to_csv(index=False).encode('utf-8'),
                           file_name=f"{run['model'].lower()}_simulation.csv",mime='text/csv')

with compare_tab:
    runs = st.session_state.get('comparison')
    if not runs:
        st.info('Click Compare all five controllers in the sidebar to generate a new comparison.')
    else:
        st.subheader('Controller performance comparison')
        st.caption(scenario_text(runs[0]))
        st.caption('All controllers use the same FloodSim settings, seed and evaluation reward. Early termination can reduce total energy and reward, so consider duration and safety together.')
        table = pd.DataFrame([summary(r) for r in runs])
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.plotly_chart(trend(runs,'water','Water level (m)',threshold=runs[0]['limits']['safe']),use_container_width=True,key='compare_water')
        st.plotly_chart(trend(runs,'rainfall','Rainfall (mm/h)'),use_container_width=True,key='compare_rain')
        c1,c2=st.columns(2)
        for col,metric in [(c1,'Energy (kWh)'),(c2,'Reward')]:
            with col:
                fig=go.Figure(go.Bar(x=table.Controller,y=table[metric],marker_color=[COLORS[n] for n in table.Controller]))
                fig.update_layout(height=300,title=metric,margin=dict(l=15,r=15,t=45,b=15))
                st.plotly_chart(fig,use_container_width=True,key='compare_'+metric)
        c3,c4=st.columns(2)
        for col,metric in [(c3,'Peak water (m)'),(c4,'Unsafe time (h)')]:
            with col:
                fig=go.Figure(go.Bar(x=table.Controller,y=table[metric],marker_color=[COLORS[n] for n in table.Controller]))
                if metric=='Peak water (m)':
                    fig.add_hline(y=runs[0]['limits']['safe'],line_dash='dash',line_color='#d97706',annotation_text='Safe limit')
                fig.update_layout(height=300,title=metric,margin=dict(l=15,r=15,t=45,b=15))
                st.plotly_chart(fig,use_container_width=True,key='compare_'+metric)
        st.download_button('Download comparison CSV',table.to_csv(index=False).encode('utf-8'),
                           file_name='controller_comparison.csv',mime='text/csv')


with training_tab:
    st.subheader('Model training analysis')
    st.caption('Saved training figures from G3 final coding.ipynb. No training is performed in this app.')
    st.markdown('[Source notebook](https://colab.research.google.com/drive/1JA7IxLnXDg1AVTGuslgBprtlaSByEIII)')
    st.info('Training curves describe the recorded notebook runs. They are not live simulation results or proof that the local checkpoint came from the identical run. Training budgets and reward measurements differ between algorithms.')
    selected = st.selectbox('Select training algorithm', ['SARSA', 'PPO', 'DQN', 'A2C', 'Baseline'], index=1, key='training_model')
    training_info = {
        'SARSA': ('Tabular reinforcement learning', {'Episodes per seed': '50', 'Final training seeds': '1, 2, 3, 4, 5', 'Selected learning rate (alpha)': '0.25', 'Discount factor (gamma)': '0.9', 'Action masking': 'Enabled'}, [('sarsa_training.png', 'Mean episode reward and sample standard deviation across five training seeds.')]),
        'PPO': ('Proximal Policy Optimization', {'Policy': 'MlpPolicy', 'Learning rate': '0.0003', 'Training iterations': '50', 'Rollout steps': '2,048', 'Batch size': '64', 'Optimization epochs per rollout': '10', 'Discount factor (gamma)': '0.99', 'GAE lambda': '0.95', 'Clipping range': '0.2', 'Training timesteps': '102,400'}, [('ppo_training.png', 'Evaluation reward (five episodes), policy gradient loss, value loss and entropy loss over 50 iterations.')]),
        'DQN': ('Deep Q-Network', {'Learning rate': '0.0001', 'Batch size': '16', 'Final training step budget': '43,200'}, [('dqn_reward.png', 'Episode rewards during final DQN training.'), ('dqn_loss.png', 'Loss per training step during final DQN training.')]),
        'A2C': ('Advantage Actor-Critic', {'Learning rate': '0.0005', 'Training iterations': '10', 'Requested timesteps per iteration': '100,000', 'Parallel environments': '8', 'Rollout steps per environment': '128', 'Discount factor (gamma)': '0.995', 'GAE lambda': '0.95', 'Entropy coefficient': '0.03', 'Network architecture': '128, 128'}, [('a2c_training.png', 'Evaluation reward, actor loss, critic loss and entropy loss over 10 iterations. The best evaluation checkpoint was saved.')]),
    }
    if selected == 'Baseline':
        st.write('The baseline uses fixed water-level rules rather than a learned policy, so there are no training curves or learned hyperparameters.')
    else:
        title, params, charts = training_info[selected]
        st.markdown(f'**{title}**')
        st.markdown('#### Recorded training configuration')
        st.dataframe(pd.DataFrame(list(params.items()), columns=['Parameter', 'Value']), hide_index=True, use_container_width=True)
        st.markdown('#### Original training graphs')
        results_dir = Path(__file__).resolve().parent / 'results'
        for filename, caption in charts:
            path = results_dir / filename
            if path.is_file():
                st.image(str(path), caption=caption, use_container_width=True)
                st.download_button('Download ' + filename, path.read_bytes(), file_name=filename, mime='image/png', key='training_download_' + filename)
            else:
                st.warning(f'Missing training graph: results/{filename}. Extract the upgrade ZIP into the project folder.')
