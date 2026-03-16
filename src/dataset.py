import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

from pycocotools.coco import COCO

class COCODataset(Dataset):
    def __init__(self, data_dir, split_file, transform=None):
        self.data_dir = data_dir
        self.split_file = split_file
        self.coco = COCO('{}/annotations/instances_{}.json'.format(data_dir, split_file))
        self.image_ids = self.coco.getImgIds()
        self.images = self.coco.loadImgs(self.image_ids)
        self.transform = transform

        self.img_to_anns = {}
        for img_id in self.image_ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            self.img_to_anns[img_id] = self.coco.loadAnns(ann_ids)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_info = self.images[index]
        img_id = img_info['id']
        img_path = os.path.join(self.data_dir, self.split_file, img_info['file_name'])

        image = np.array(Image.open(img_path).convert("RGB"))

        mask = np.zeros((img_info['height'], img_info['width']), dtype=np.int64)
        for ann in self.img_to_anns[img_id]:
            ann_mask = self.coco.annToMask(ann)
            mask[ann_mask == 1] = ann['category_id']

        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        return image, mask


if __name__ == "__main__":
    coco = COCODataset("data", "train2017")

    image, mask = coco[1]

    import matplotlib.pyplot as plt
    plt.imshow(image)
