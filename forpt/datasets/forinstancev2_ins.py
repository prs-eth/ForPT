import numpy as np

from .builder import DATASETS
from .forinstancev2 import ForInstanceV2Dataset


@DATASETS.register_module()
class ForInstanceV2InsDataset(ForInstanceV2Dataset):
    """FOR-instanceV2 for tree instance segmentation.

    Every scene folder holds ``coord.npy``, ``segment.npy`` (0 ground,
    1 wood, 2 leaf) and ``instance.npy`` (tree id). Training scenes are
    tiles; val/test scenes are whole plots, segmented by the model with
    sliding cylinders.

    During training, crops without at least one tree are replaced by a crop
    of another random scene.
    """

    def prepare_train_data(self, idx):
        while True:
            data_dict = super().prepare_train_data(idx)
            instance = data_dict["instance"]
            if len(instance) > 0 and len(np.unique(np.asarray(instance))) >= 2:
                return data_dict
            idx = np.random.randint(len(self))

    def prepare_test_data(self, idx):
        return self.transform(self.get_data(idx))
