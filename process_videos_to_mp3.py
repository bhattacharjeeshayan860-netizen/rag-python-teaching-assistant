#convertin the videos to mp3

import os
import subprocess
files=os.listdir("videos")
for file in files:
    print(file)
    tutorial_num=file.split("-")[1].split()[1].split(".")[0]
    file_name=file.split("Python Tutorial - Day")[0].strip()
    #print(file_name,tutorial_num)
    subprocess.run(["ffmpeg","-i",f"videos/{file}",f"audios/{file_name}_{tutorial_num}.mp3"])