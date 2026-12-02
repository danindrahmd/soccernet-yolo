import sys
from SoccerNet.Downloader import SoccerNetDownloader
d = SoccerNetDownloader(LocalDirectory=sys.argv[1])
d.password = sys.argv[2]
d.downloadDataTask(task="tracking", split=["test"])
