import cv2
import xml.etree.ElementTree as ET
from pathlib import Path

img_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_homo_noisy/test"
xml_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/Annotations_homo_noisy/infrared_test"

xml_files = list(Path(xml_root).rglob("*.xml"))

for xml_file in xml_files[50:100]:

    stem = xml_file.stem
    img_path = Path(img_root) / f"{stem}.jpg"

    if not img_path.exists():
        print("missing image:", img_path)
        continue

    img = cv2.imread(str(img_path))

    tree = ET.parse(str(xml_file))
    root = tree.getroot()

    for obj in root.findall("object"):
        bnd = obj.find("bndbox")

        x1 = int(bnd.find("xmin").text)
        y1 = int(bnd.find("ymin").text)
        x2 = int(bnd.find("xmax").text)
        y2 = int(bnd.find("ymax").text)

        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)

    cv2.imshow("bbox", img)

    key = cv2.waitKey(0)
    if key == 27:
        break


cv2.destroyAllWindows()
