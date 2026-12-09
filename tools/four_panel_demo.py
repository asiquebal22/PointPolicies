#!/usr/bin/env python3
"""Render matched source observation, point forecast and predicted-action replay.

No inference, grasp correction, scene reconstruction or trajectory interpolation.
The bottom-left is ORIGINAL dataset footage, not the recorded-command replay.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def nearest(clock, queries):
    import numpy as np
    clock=np.asarray(clock);queries=np.asarray(queries)
    right=np.searchsorted(clock,queries).clip(0,len(clock)-1)
    left=(right-1).clip(0)
    return np.where(abs(clock[left]-queries)<=abs(clock[right]-queries),left,right)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True,help='Original readme_demo.py pack output')
    p.add_argument('--replay',type=Path,required=True,help='Exact local MuJoCo output directory')
    p.add_argument('--replay-bundle',type=Path,required=True,help='Bundle used for that replay')
    p.add_argument('--output',type=Path,required=True,help='Output GIF; matching MP4 and provenance JSON also saved')
    p.add_argument('--fps',type=int,default=8)
    p.add_argument('--width',type=int,default=1000)
    a=p.parse_args()
    if not 1<=a.fps<=20 or not 720<=a.width<=1400:raise ValueError('Use fps 1–20 and width 720–1400')
    if a.output.suffix.lower()!='.gif':raise ValueError('--output must end in .gif')
    if any(a.output.with_suffix(s).exists() for s in ('.gif','.mp4','.json')):raise FileExistsError('Choose a new output filename')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(a.output.parent/'.matplotlib_cache'))
    import cv2
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt,font_manager,ticker
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from PIL import Image,ImageDraw,ImageFont,ImageOps
    replay_meta=json.loads((a.replay_bundle/'bundle.json').read_text())
    results=json.loads((a.replay/'results.json').read_text())
    configuration=json.loads((a.replay/'configuration.json').read_text())
    recorded_trace=json.loads((a.replay/'recorded_trace.json').read_text())
    predicted_trace=json.loads((a.replay/'predicted_trace.json').read_text())
    for name,expected in replay_meta['files'].items():
        if sha(a.replay_bundle/name)!=expected:raise ValueError('Replay bundle changed: '+name)
    with tempfile.TemporaryDirectory(prefix='pointpolicies_four_panel_') as temporary:
        root=Path(temporary)
        with zipfile.ZipFile(a.bundle) as z:
            expected={'recorded.mp4','prediction.npz','demo_source.json'}
            if set(z.namelist())!=expected:raise ValueError('Expected the three-file source-video/forecast bundle')
            for name in expected:(root/name).write_bytes(z.read(name))
        m=json.loads((root/'demo_source.json').read_text())
        for key in ('video_id','instruction','checkpoint_sha256','anchor_frame'):
            if m[key]!=replay_meta[key]:raise ValueError('Source forecast/replay mismatch: '+key)
        if m['schema']!='pointpolicies_readme_demo_v1' or m['dataset']!='molmospaces':raise ValueError('Expected MolmoSpaces source forecast')
        if not m.get('split_membership',{}).get('verified'):raise ValueError('Frozen-manifest split membership must be verified')
        if m['anchor_frame']!=0:raise ValueError('This homepage layout explicitly starts at original frame zero')
        if sha(root/'recorded.mp4')!=m['source_video_sha256'] or sha(root/'prediction.npz')!=m['prediction_sha256']:
            raise ValueError('Packed source file checksum mismatch')
        with np.load(root/'prediction.npz',allow_pickle=False) as z:
            xyz=z['xyz_m'].copy();initial=z['initial_xyz'].copy();roles=z['roles'].copy()
            times=z['times_s'].copy();ids=z['frame_indices'].copy();anchor=int(z['anchor_frame'])
        video_times=np.asarray(m['video_times_s'])
        if xyz.shape!=(len(times),len(roles),3) or initial.shape!=(len(roles),3):raise ValueError('Point shapes differ')
        if not np.isfinite(xyz).all() or not np.isfinite(initial).all():raise ValueError('Nonfinite forecast points')
        if anchor!=0 or len(times)==0 or (np.diff(times)<=0).any() or (np.diff(ids)<=0).any() or ids[0]<=0:raise ValueError('Native forecast frame identities missing')
        if ids[-1]>=len(video_times) or not np.isin(roles,[0,1,2,3]).all():raise ValueError('Invalid frame IDs/roles')
        source_clock=video_times-video_times[0]
        if not np.allclose(source_clock[ids],times,atol=.002,rtol=0):raise ValueError('Forecast and source clocks differ; no guessed offset applied')
        dt=float(configuration['policy_dt_s'])
        replay_clock=np.r_[0.,[r['time_s'] for r in predicted_trace]]
        if not np.allclose(replay_clock,np.arange(len(replay_clock))*dt,atol=1e-6,rtol=0):raise ValueError('Replay frame clock is not contiguous')
        # Bind the output traces to the exact exported commands, not a similarly
        # named directory: native controller may clip only to [-,255] gripper.
        with np.load(a.replay_bundle/'predictions.npz',allow_pickle=False) as z:
            commands=z['commands'];ends=z['end_times_s']
        applied=np.array([r['applied'] for r in predicted_trace[:len(commands)]])
        expected_commands=commands.copy();expected_commands[:,7]=expected_commands[:,7].clip(0,255)
        if not np.allclose(applied,expected_commands,atol=1e-6,rtol=0):raise ValueError('Replay trace does not execute this bundle')
        original=cv2.VideoCapture(str(root/'recorded.mp4'))
        predicted=cv2.VideoCapture(str(a.replay/'predicted.mp4'))
        if not original.isOpened() or not predicted.isOpened():raise RuntimeError('Could not open both real input videos')
        if int(original.get(cv2.CAP_PROP_FRAME_COUNT))!=len(video_times):raise ValueError('Source frame count/clock mismatch')
        if int(predicted.get(cv2.CAP_PROP_FRAME_COUNT))!=len(replay_clock):raise ValueError('Replay frame count/trace mismatch')
        native_fps=original.get(cv2.CAP_PROP_FPS);replay_fps=predicted.get(cv2.CAP_PROP_FPS)
        if native_fps<=0 or not np.isfinite(source_clock).all() or (np.diff(source_clock)<=0).any():raise ValueError('Invalid source frame clock')
        # The dataset clock shared with point labels is authoritative for frame
        # identity. Container average FPS may include a different final-duration
        # convention. No source-frame offset or trajectory timing is guessed.
        container_clock_max_difference_s=float(abs(source_clock-np.arange(len(source_clock))/native_fps).max())
        if abs(replay_fps-1/dt)>.001:raise ValueError('Replay encoded FPS/clock mismatch')
        duration=min(float(source_clock[ids[-1]]),float(replay_clock[-1]),float(ends[-1]))
        display=np.arange(0,duration+1e-7,1/a.fps)
        source_indices=nearest(source_clock,display);replay_indices=nearest(replay_clock,display)
        point_clock=np.r_[0.,times];positions=np.concatenate((initial[None],xyz));point_indices=nearest(point_clock,display)
        # Initial source frame is the true original t=0, never a simulator render.
        ok,image=original.read()
        if not ok:raise RuntimeError('Cannot decode original frame zero')
        original_initial=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));original.set(cv2.CAP_PROP_POS_FRAMES,0)
        width=a.width;width+=width%2;gap=20;margin=24;panel=(width-2*margin-gap)//2
        image_height=int(panel*9/16);header=100;title_height=26;caption_height=58;row_height=title_height+image_height+caption_height
        height=header+row_height*2+64;height+=height%2
        background='#ffffff';text='#1f2328';secondary='#59636e';edge='#d1d9e0'
        font_path=font_manager.findfont('DejaVu Sans')
        font=ImageFont.truetype(font_path,14);small=ImageFont.truetype(font_path,12)
        heading=ImageFont.truetype(font_path,18);brand=ImageFont.truetype(font_path,25)
        colors=['#c13585','#007c91','#b46500','#64748b'];names=['Object','Gripper','Context','Surface']
        fig=plt.figure(figsize=(panel/100,image_height/100),dpi=100,facecolor=background)
        ax=fig.add_subplot(projection='3d',facecolor=background)
        lo=positions.reshape(-1,3).min(0);hi=positions.reshape(-1,3).max(0);center=(lo+hi)/2;radius=max(float((hi-lo).max())*.56,.05)
        for axis,c in zip(('x','y','z'),center):getattr(ax,'set_'+axis+'lim')(c-radius,c+radius)
        ax.set_box_aspect((1,1,1));ax.view_init(elev=22,azim=-64)
        ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)');ax.tick_params(labelsize=7,pad=0)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.set_major_locator(ticker.MaxNLocator(4));axis.pane.fill=False;axis._axinfo['grid']['color']=(.5,.5,.5,.15)
        fig.subplots_adjust(left=0,right=.94,bottom=.12,top=1.)
        scatters={};trails={}
        for role in np.unique(roles):
            role=int(role);mask=roles==role
            scatters[role]=ax.scatter(*initial[mask].T,s=10 if role<2 else 5,c=colors[role],depthshade=False,alpha=1 if role<2 else .65)
            if role<2:
                trails[role]=Line3DCollection(np.repeat(initial[mask,None,:],2,axis=1),colors=colors[role],linewidths=.6,alpha=.35)
                ax.add_collection3d(trails[role])
        source_frame=None;pred_frame=None;source_last=-1;pred_last=-1
        a.output.parent.mkdir(parents=True,exist_ok=True)
        mp4=a.output.with_suffix('.mp4')
        # Use an existing encoder; do not install/replace any environment packages.
        import shutil
        encoder=shutil.which('ffmpeg')
        if not encoder:
            import imageio_ffmpeg
            encoder=imageio_ffmpeg.get_ffmpeg_exe()
        process=subprocess.Popen([encoder,'-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
            '-r',str(a.fps),'-i','-','-an','-c:v','libx264','-threads','1','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],stdin=subprocess.PIPE)
        def paste(canvas,picture,left,top):
            picture=ImageOps.contain(picture,(panel,image_height))
            canvas.paste(picture,(left+(panel-picture.width)//2,top))
        def wrap(draw,message,left,top,max_width,font_value):
            line=''
            for word in message.split():
                trial=(line+' '+word).strip()
                if line and draw.textlength(trial,font=font_value)>max_width:
                    draw.text((left,top),line,font=font_value,fill=secondary);top+=19;line=word
                else:line=trial
            if line:draw.text((left,top),line,font=font_value,fill=secondary)
        try:
            for n,(clock,si,ri,pi) in enumerate(zip(display,source_indices,replay_indices,point_indices)):
                while source_last<int(si):
                    ok,source_frame=original.read();source_last+=1
                    if not ok:raise RuntimeError('Source video ended early')
                while pred_last<int(ri):
                    ok,pred_frame=predicted.read();pred_last+=1
                    if not ok:raise RuntimeError('Replay video ended early')
                for role,scatter in scatters.items():
                    mask=roles==role;scatter._offsets3d=tuple(positions[pi,mask].T)
                    if role in trails:
                        start=max(0,int(np.searchsorted(point_clock,point_clock[pi]-1.)))
                        trails[role].set_segments(positions[start:pi+1,mask].transpose(1,0,2))
                fig.canvas.draw();plot=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy())
                frame=Image.new('RGB',(width,height),background);draw=ImageDraw.Draw(frame)
                draw.text((margin,15),'PointPolicies',font=brand,fill=text)
                draw.text((margin,50),'Language-Conditioned Point World Models for Robot Learning',font=font,fill=secondary)
                draw.text((margin,75),f"MolmoSpaces · {m['split']} example · simulated demonstration",font=small,fill=secondary)
                lefts=[margin,margin+panel+gap];tops=[header,header+row_height]
                titles=['Initial frame + instruction','Predicted joint point trajectories','Recorded demonstration','Predicted-action rollout in MuJoCo']
                for j,title in enumerate(titles):draw.text((lefts[j%2]+panel/2,tops[j//2]),title,font=heading,fill=text,anchor='mt')
                paste(frame,original_initial,lefts[0],tops[0]+title_height)
                paste(frame,plot,lefts[1],tops[0]+title_height)
                paste(frame,Image.fromarray(cv2.cvtColor(source_frame,cv2.COLOR_BGR2RGB)),lefts[0],tops[1]+title_height)
                # Crop only the replay encoder's 64px diagnostic text header;
                # preserve its complete rendered camera image.
                paste(frame,Image.fromarray(cv2.cvtColor(pred_frame[64:],cv2.COLOR_BGR2RGB)),lefts[1],tops[1]+title_height)
                cap_top=tops[0]+title_height+image_height+8
                wrap(draw,m['instruction'],lefts[0],cap_top,panel,font)
                legend_x=lefts[1]
                for role in sorted(scatters):
                    draw.ellipse((legend_x,cap_top+4,legend_x+7,cap_top+11),fill=colors[role]);draw.text((legend_x+12,cap_top),names[role],font=small,fill=secondary);legend_x+=panel//4
                draw.text((lefts[1],cap_top+22),'Saved model forecast · fixed context and surface',font=small,fill=secondary)
                lower=tops[1]+title_height+image_height+8
                draw.text((lefts[0],lower),'Original dataset video',font=small,fill=secondary)
                draw.text((lefts[1],lower),'Actual physics execution of predicted commands',font=small,fill=secondary)
                draw.line((margin,height-56,width-margin,height-56),fill=edge)
                draw.text((margin,height-46),f'{clock:.2f} s · initial image fixed · native frames sampled at 1× speed',font=small,fill=secondary)
                draw.text((margin,height-26),'Experimental phase-balanced checkpoint · reconstructed MuJoCo scene',font=small,fill=secondary)
                process.stdin.write(frame.tobytes())
                if n%32==0:print(f'Rendered {n+1}/{len(display)} frames',flush=True)
        finally:
            original.release();predicted.release();plt.close(fig)
            process.stdin.close();code=process.wait()
        if code:raise RuntimeError('MP4 encoding failed')
        # Palette optimization uses only changing pixels so the large static
        # initial image cannot dominate color allocation. Keep every output time.
        gif_width=min(width,800)
        filters=(f'[0:v]scale={gif_width}:-1:flags=lanczos,split[a][b];'
                 '[a]palettegen=max_colors=128:stats_mode=diff[p];'
                 '[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle')
        subprocess.run([encoder,'-v','error','-i',str(mp4),'-filter_complex',filters,
                        '-loop','0',str(a.output)],check=True)
        m.pop('video_times_s')
        provenance=dict(source=m,replay_checkpoint_sha256=replay_meta['checkpoint_sha256'],
            replay_bundle_files=replay_meta['files'],source_replay_sha256=sha(a.replay/'predicted.mp4'),
            layout=['original initial frame + exact instruction','saved predicted 3D point trajectories',
                    'original dataset demonstration video','actual predicted-action MuJoCo replay'],
            display_fps=a.fps,display_frames=len(display),display_width=width,display_height=height,
            panel_media_aspect='16:9',panel_title_band_px=title_height,panel_title_alignment='centered immediately above top-aligned media',
            selected_native_source_frame_indices=source_indices.tolist(),selected_native_prediction_indices=point_indices.tolist(),
            selected_native_replay_frame_indices=replay_indices.tolist(),display_times_s=display.tolist(),
            source_encoded_average_fps=native_fps,source_clock='saved dataset video_times_s indexed by original frame identity',
            source_container_clock_max_difference_s=container_clock_max_difference_s,
            trajectories_interpolated=False,points_regenerated=False,playback_speed=1.,replay_header_crop_px=64,
            replay_tail_beyond_common_forecast_span_omitted=True,original_initial_frame=0,
            replay_is_saved_pose_reconstruction_not_bit_exact=True,
            replay_results=results['results'],recorded_control_passed=results['recorded_control_passed_for_comparison'],
            predicted_pick_place_succeeded=results['prediction_pick_place_succeeded'],
            gif_sha256=sha(a.output),mp4_sha256=sha(mp4),gif_width=gif_width,
            gif_optimization='128-color palette from changing pixels; spatial scale only; no temporal resampling')
        # Do not publish private machine paths stored inside replay result JSON.
        for result in provenance['replay_results'].values():result.pop('video',None)
        a.output.with_suffix('.json').write_text(json.dumps(provenance,indent=2)+'\n')
        print(a.output.resolve());print(mp4.resolve());print('GIF MiB:',a.output.stat().st_size/1024**2)


if __name__=='__main__':main()
