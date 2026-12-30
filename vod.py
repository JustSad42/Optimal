"""Single public replay imports. No cookies, playlist expansion or live recording."""
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import re
import os
import json
import subprocess as sp
import tempfile
import time


def canonical_link(raw):
    u=urlsplit(raw.strip())
    if u.scheme!='https' or u.username or u.password or u.port or not u.hostname:
        raise ValueError('Paste a public HTTPS YouTube or Twitch recording link.')
    host=u.hostname.removeprefix('www.').removeprefix('m.')
    path=u.path.rstrip('/')
    video=''
    if host=='youtu.be':
        video=path[1:]
    if host=='youtube.com':
        if path=='/watch':
            video=parse_qs(u.query).get('v',[''])[0]
        elif re.fullmatch(r'/(shorts|live|embed)/[\w-]+',path):
            video=path.split('/')[-1]
    if re.fullmatch(r'[a-zA-Z0-9_-]{11}',video):
        return 'https://www.youtube.com/watch?v='+video,'yt-'+video
    if host=='twitch.tv' and re.fullmatch(r'/videos/[0-9]+',path):
        return 'https://www.twitch.tv'+path,'tw-'+path.split('/')[-1]
    if host=='clips.twitch.tv' or (host=='twitch.tv' and re.fullmatch(r'/\w+/clip/[\w-]+',path)):
        slug=path.split('/')[-1]
        if re.fullmatch('[a-zA-Z0-9_-]{3,150}',slug):
            return 'https://clips.twitch.tv/'+slug,'clip-'+slug
    raise ValueError('Use a single YouTube video, Twitch VOD or Twitch clip link.')


def video_info(path):
    data=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=start_time:format=duration','-of','json',str(path)],
        creationflags=0x08000000))
    return float(data['streams'][0].get('start_time',0)),float(data['format']['duration'])


def resolve(raw):
    import yt_dlp
    url,key=canonical_link(raw)
    fmt='bv[height<=1080][vcodec^=avc]/bv[height<=1080]' if key.startswith('yt-') else 'best[height<=1080]'
    with yt_dlp.YoutubeDL(dict(quiet=True,no_warnings=True,noplaylist=True,
                              cachedir=False,socket_timeout=15,retries=2,format=fmt)) as client:
        info=client.extract_info(url,download=False)
    if info.get('is_live') or not info.get('duration') or not info.get('url','').startswith('https://'):
        raise ValueError('Only completed, public recordings with a known duration are supported.')
    return key,info


def fetch(raw,folder,notify,stop,limit=None):
    _,key=canonical_link(raw)
    folder=Path(folder).resolve()
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/(key+('-sample'+str(limit) if limit else '')+'.mp4')
    if dest.is_file():
        video_info(dest)
        return str(dest)
    notify('Checking the public recording...')
    key,info=resolve(raw)
    duration=min(limit,info['duration']) if limit else info['duration']
    if stop.is_set():raise InterruptedError
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        partial=Path(tmp)/'video.mp4'
        args=['ffmpeg','-nostdin','-v','error','-rw_timeout','25000000',
              '-user_agent',info.get('http_headers',{}).get('User-Agent','Mozilla/5.0'),
              '-i',info['url'],'-map','0:v:0','-an','-c:v','copy']
        if limit:args+=['-t',str(limit)]
        args+=['-f','mp4','-progress','pipe:1',str(partial)]
        with sp.Popen(args,stdout=sp.PIPE,stderr=sp.DEVNULL,creationflags=0x08000000) as proc:
            import threading
            def watch():
                while proc.poll() is None:
                    if stop.wait(.25):
                        proc.terminate()
                        return
            threading.Thread(target=watch,daemon=True).start()
            for line in proc.stdout:
                if line.startswith(b'out_time_us='):
                    stamp=line.strip().split(b'=')[1]
                    if stamp.isdigit():notify(f'Importing silent video   {min(100,int(stamp)/10000/duration):.1f}%')
            if stop.is_set():raise InterruptedError
            if proc.wait():raise ValueError('Stream unavailable. Check FFmpeg, public access and free disk space.')
        _,length=video_info(partial)
        if length<duration-max(2,duration*.005):
            raise ValueError('Recording ended early. Retry or open a local copy.')
        os.replace(partial,dest)
    return str(dest)


def stamp(t):
    return f'{int(t)//3600:02d}:{int(t)//60%60:02d}:{int(t)%60:02d}'
