"""Preview-only settings, independent of ML recipe."""
from dataclasses import dataclass
import roi_config

@dataclass(frozen=True)
class PatchSettings:
    groups: tuple
    tile: int = 256
    overlap: int = 64
    overrides: tuple = ()  # (group, tile, overlap)
    min_fill: int = 0
    orientation: str = 'filename'
    def __post_init__(self):
        if not self.groups or len(set(self.groups)) != len(self.groups) or not set(self.groups)<=set(roi_config.NAMES):raise ValueError('Select valid ROI groups')
        if not 0<=self.min_fill<=100:raise ValueError('Minimum ROI fill must be 0–100%')
        if self.orientation not in ('filename','top','bottom','auto'):raise ValueError('Invalid orientation')
        seen=set()
        for g,t,o in self.overrides:
            if g not in self.groups or g in seen:raise ValueError('Invalid group override')
            self.validate(t,o);seen.add(g)
        self.validate(self.tile,self.overlap)
    @staticmethod
    def validate(t,o):
        if not 64<=t<=1024 or not 0<=o<t:raise ValueError('Tile must be 64–1024 px and overlap smaller than tile')
    def dimensions(self,g):
        return next(((t,o) for name,t,o in self.overrides if name==g),(self.tile,self.overlap))
