import os
import urllib.request
import urllib.error


MODELS_DIR = "models"

FILES = {
    "age_deploy.prototxt": [
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt",
        "https://raw.githubusercontent.com/spmallick/learnopencv/main/AgeGender/age_deploy.prototxt",
    ],
    "age_net.caffemodel": [
        "https://www.dropbox.com/s/xfb20y596869vbb/age_net.caffemodel?dl=1",
    ],
    "gender_deploy.prototxt": [
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt",
        "https://raw.githubusercontent.com/spmallick/learnopencv/main/AgeGender/gender_deploy.prototxt",
    ],
    "gender_net.caffemodel": [
        "https://www.dropbox.com/s/iyv483wz7ztr9gh/gender_net.caffemodel?dl=1",
    ],
}


def download_file(name, urls):
    path = os.path.join(MODELS_DIR, name)
    if os.path.exists(path):
        print(f"Skipping existing file: {path}")
        return

    last_error = None
    for url in urls:
        try:
            print(f"Downloading {name} from: {url}")
            urllib.request.urlretrieve(url, path)
            print(f"Saved: {path}")
            return
        except urllib.error.URLError as exc:
            last_error = exc
            print(f"Failed from {url}: {exc}")

    raise RuntimeError(f"Could not download {name}. Last error: {last_error}")


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    for filename, source_urls in FILES.items():
        download_file(filename, source_urls)
    print("Done. Age and gender models are ready.")
