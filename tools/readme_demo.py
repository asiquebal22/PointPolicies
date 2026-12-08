#!/usr/bin/env python3
"""Package a saved forecast with its source video, then render a README GIF.

Uses saved predictions only. No model inference, simulator replay, later-anchor
selection, ground-truth point substitution, or trajectory interpolation occurs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pack(args):
    import numpy as np
    folder = Path(args.prediction).expanduser().resolve()
    report = json.loads((folder / 'prediction.json').read_text())
    row = report['source']
    membership = None
    if args.require_split:
        if row.get('split') != args.require_split:
            raise ValueError(f"Requested {args.require_split} split; saved forecast is {row.get('split')!r}")
        frozen = Path(report['checkpoint']).expanduser().parent / 'frozen_manifest.json'
        corpus = json.loads(frozen.read_text())['records']
        matches = [r for r in corpus if (r['dataset'],r['video_id']) == (row['dataset'],row['video_id'])]
        if len(matches) != 1 or matches[0]['split'] != args.require_split:
            raise ValueError('Example is not uniquely present in the requested split of this checkpoint run')
        for field in ('instruction','record_sha256','initial_image_sha256'):
            if row.get(field) != matches[0].get(field):
                raise ValueError(f'Saved example differs from the frozen corpus: {field}')
        membership = dict(verified=True,split=args.require_split,frozen_manifest_sha256=sha256(frozen),
                          method='unique dataset/video identity, split and source fields matched to checkpoint run frozen manifest')
    if not row.get('video'):
        raise ValueError('This forecast has no matching recorded video; initial-only forecasts cannot supply a demonstration.')
    video = Path(row['video']).expanduser()
    if not video.is_absolute():
        raise ValueError('Expected the resolved original source video path in prediction.json')
    if row.get('video_sha256') and sha256(video) != row['video_sha256']:
        raise ValueError('Source video differs from the forecast metadata')
    with np.load(folder / 'prediction.npz', allow_pickle=False) as z:
        anchor = int(z['anchor_frame'])
        frames = z['frame_indices'].copy()
        if np.any(frames < 0):
            raise ValueError('Forecast lacks native recorded-frame identities')
    record = Path(row['record'])
    if row.get('record_sha256') and sha256(record) != row['record_sha256']:
        raise ValueError('Source point record differs from forecast metadata')
    with np.load(record, allow_pickle=False) as z:
        video_times = z['video_times_s'].tolist()
    metadata = dict(schema='pointpolicies_readme_demo_v1', dataset=row['dataset'],
        video_id=row['video_id'], split=row.get('split'), instruction=report['instruction'],
        anchor_frame=anchor, checkpoint_name=Path(report['checkpoint']).name,
        checkpoint_sha256=report.get('checkpoint_sha256'), experiment=report.get('experiment'),
        initial_robot_state_as_input=report.get('initial_robot_state_as_input', False),
        video_times_s=video_times, source_video_sha256=sha256(video),
        prediction_sha256=sha256(folder / 'prediction.npz'),
        predictions_modified=False, left_panel='original recorded source video',
        right_panel='saved model-predicted point trajectories; no action execution',
        split_membership=membership)
    output = Path(args.output).expanduser()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(video, 'recorded.mp4')
        archive.write(folder / 'prediction.npz', 'prediction.npz')
        archive.writestr('demo_source.json', json.dumps(metadata, indent=2) + '\n')
    print(output.resolve())


def render(args):
    import numpy as np
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager, ticker
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    if args.fps < 1 or args.fps > 30 or args.width < 600 or args.width > 1600:
        raise ValueError('Use fps in [1,30] and width in [600,1600]')
    out = Path(args.output).expanduser()
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    with tempfile.TemporaryDirectory(prefix='pointpolicies_demo_') as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(args.bundle) as archive:
            expected = {'recorded.mp4', 'prediction.npz', 'demo_source.json'}
            if set(archive.namelist()) != expected:
                raise ValueError('Expected only the three files written by the pack command')
            for name in expected:
                (root / name).write_bytes(archive.read(name))
        metadata = json.loads((root / 'demo_source.json').read_text())
        if metadata['schema'] != 'pointpolicies_readme_demo_v1':
            raise ValueError('Unknown demo package')
        if sha256(root / 'recorded.mp4') != metadata['source_video_sha256'] or sha256(root / 'prediction.npz') != metadata['prediction_sha256']:
            raise ValueError('Demo package identity mismatch')
        with np.load(root / 'prediction.npz', allow_pickle=False) as z:
            xyz = z['xyz_m'].copy()
            initial = z['initial_xyz'].copy()
            roles = z['roles'].copy()
            times = z['times_s'].copy()
            ids = z['frame_indices'].copy()
            anchor = int(z['anchor_frame'])
        if xyz.shape != (len(times), len(roles), 3) or initial.shape != (len(roles), 3):
            raise ValueError('Malformed point arrays')
        if not len(times) or np.any(np.diff(times) <= 0) or times[0] <= 0 or np.any(np.diff(ids) <= 0) or np.any(ids <= anchor):
            raise ValueError('Expected ordered, native, strictly future predictions')
        if anchor != metadata['anchor_frame'] or not np.isin(roles, [0,1,2,3]).all():
            raise ValueError('Anchor/role mismatch')
        video_times = np.asarray(metadata['video_times_s'])
        if ids[-1] >= len(video_times) or not np.isfinite(xyz).all() or not np.isfinite(initial).all():
            raise ValueError('Invalid frame IDs or nonfinite output points')
        # The display follows the video clock and looks up exact saved prediction
        # indices. Physical query times remain unchanged in the source NPZ.
        relative = np.r_[0., video_times[ids] - video_times[anchor]]
        source_ids = np.r_[anchor, ids].astype(int)
        positions = np.concatenate((initial[None], xyz), axis=0)
        if np.any(np.diff(relative) <= 0):
            raise ValueError('Video timestamps must increase')
        display = np.arange(0, relative[-1] + .5 / args.fps, 1 / args.fps)
        chosen = np.abs(relative[:,None] - display[None]).argmin(axis=0)
        chosen[-1] = len(relative)-1
        panel = args.width // 2
        height = int(panel * .8)
        bg = '#111722'
        font_path = font_manager.findfont('DejaVu Sans')
        font = ImageFont.truetype(font_path, max(12,args.width//70))
        heading = ImageFont.truetype(font_path, max(15,args.width//56))
        colors = ['#f35bba','#48d7e6','#f9bb58','#9aa8c1']
        names = ['Object','Gripper','Context','Surface']
        fig = plt.figure(figsize=(panel/100,height/100), dpi=100, facecolor=bg)
        ax = fig.add_subplot(projection='3d', facecolor=bg)
        finite = positions.reshape(-1,3)
        low, high = finite.min(0), finite.max(0)
        center=(low+high)/2
        radius=max(float((high-low).max())*.56,.05)
        for axis, value in zip(('x','y','z'),center):
            getattr(ax,'set_'+axis+'lim')(value-radius,value+radius)
        ax.set_box_aspect((1,1,1))
        ax.view_init(elev=22,azim=-64)
        ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)')
        ax.tick_params(colors='#a6b1c3',labelsize=7,pad=0)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.set_major_locator(ticker.MaxNLocator(4))
            axis.label.set_color('#a6b1c3')
            axis.pane.fill=False
            axis._axinfo['grid']['color']=(.4,.5,.65,.15)
            axis.line.set_color('#46536b')
        fig.subplots_adjust(left=.02,right=.97,bottom=.13,top=.98)
        scatters={}
        trails={}
        for role in np.unique(roles):
            role=int(role);mask=roles==role
            scatters[role]=ax.scatter(*initial[mask].T,s=10 if role<2 else 5,c=colors[role],alpha=1 if role<2 else .65,depthshade=False)
            if role<2:
                trails[role]=Line3DCollection(np.repeat(initial[mask,None,:],2,axis=1),colors=colors[role],linewidths=.6,alpha=.35)
                ax.add_collection3d(trails[role])
        cap=cv2.VideoCapture(str(root/'recorded.mp4'))
        if not cap.isOpened():
            raise RuntimeError('Could not open original demonstration video')
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(video_times):
            raise ValueError('Original video frame count differs from the saved source clock')
        native_fps=cap.get(cv2.CAP_PROP_FPS)
        if native_fps<=0 or not np.allclose(video_times-video_times[0],np.arange(len(video_times))/native_fps,atol=2e-4,rtol=0):
            raise ValueError('Saved clock and encoded video differ; no playback offset or retiming is guessed')
        frames=[]
        last_frame=-1
        video_frame=None
        try:
            for sample in chosen:
                target=int(source_ids[sample])
                while last_frame < target:
                    ok,video_frame=cap.read();last_frame+=1
                    if not ok:raise RuntimeError('Original video ended early')
                for role,scatter in scatters.items():
                    mask=roles==role
                    scatter._offsets3d=tuple(positions[sample,mask].T)
                    if role in trails:
                        start=max(0,int(np.searchsorted(relative,relative[sample]-1.)))
                        trails[role].set_segments(positions[start:sample+1,mask].transpose(1,0,2))
                fig.canvas.draw()
                plot=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy())
                frame=Image.new('RGB',(args.width,height+112),bg)
                draw=ImageDraw.Draw(frame)
                draw.text((16,14),'RECORDED DEMONSTRATION',font=heading,fill='#f0f4fc')
                draw.text((panel+16,14),'PREDICTED 3D POINT TRAJECTORIES',font=heading,fill='#f0f4fc')
                source=Image.fromarray(cv2.cvtColor(video_frame,cv2.COLOR_BGR2RGB))
                source=ImageOps.contain(source,(panel-16,height))
                frame.paste(source,((panel-source.width)//2,48+(height-source.height)//2))
                frame.paste(plot,(panel,48))
                draw=ImageDraw.Draw(frame)
                draw.line((panel,48,panel,height+48),fill='#34425b',width=2)
                x=panel+20
                for role in sorted(scatters):
                    draw.ellipse((x,height+57,x+7,height+64),fill=colors[role])
                    draw.text((x+12,height+51),names[role],font=font,fill='#d5dce9')
                    x+=int(panel/4)
                draw.text((16,height+54),f'{relative[sample]:.2f} s after saved anchor | source frame {target}',font=font,fill='#c0cadc')
                short=metadata['instruction']
                source_label=f"{metadata['dataset']} / {metadata.get('split') or 'split unknown'}"
                if metadata['dataset']=='molmospaces':source_label+=' (simulated)'
                while draw.textlength(source_label+' | '+short,font=font)>args.width-32:
                    short=short[:-4]+'...'
                draw.text((16,height+83),source_label+' | '+short,font=font,fill='#e6edf9')
                frames.append(frame)
        finally:
            cap.release();plt.close(fig)
        # One global palette reduces color flicker between GIF frames.
        samples=np.linspace(0,len(frames)-1,min(12,len(frames)),dtype=int)
        palette_sheet=Image.new('RGB',(args.width,frames[0].height*len(samples)))
        for i,j in enumerate(samples):palette_sheet.paste(frames[j],(0,i*frames[0].height))
        palette=palette_sheet.quantize(colors=192)
        encoded=[f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
        out.parent.mkdir(parents=True,exist_ok=True)
        encoded[0].save(out,save_all=True,append_images=encoded[1:],duration=round(1000/args.fps/10)*10,loop=0,optimize=False,disposal=1)
        metadata.pop('video_times_s')
        metadata.update(display_fps=args.fps,display_frames=len(frames),width=args.width,
            gif_sha256=sha256(out),native_timestamps_sampled=True,trajectories_interpolated=False,
            display_note='Display samples nearest native predicted/source frame pairs; source-time labels identify each pair.',
            gif_duration_ms_quantized_to=10,physics_execution_success_evaluated=False)
        out.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print(out.resolve())
        print(f'{len(frames)} display frames | {out.stat().st_size/1024**2:.2f} MiB | repeats automatically')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('pack');p.add_argument('--prediction',required=True);p.add_argument('--output',required=True)
    p.add_argument('--require-split',choices=('train','validation','test'),help='Verify membership against the checkpoint run frozen manifest before export')
    r=sub.add_parser('render');r.add_argument('--bundle',required=True);r.add_argument('--output',required=True)
    r.add_argument('--fps',type=int,default=10);r.add_argument('--width',type=int,default=1000)
    args=parser.parse_args()
    (pack if args.command=='pack' else render)(args)


if __name__=='__main__':main()
