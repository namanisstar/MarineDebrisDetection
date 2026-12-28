"""Centralized paths, constants, and debris class definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLES_DIR = PROJECT_ROOT / "sample_images"
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "marine_debris.db"
CUSTOM_MODEL_PATH = MODELS_DIR / "marine_debris_model.pt"
FATHOMNET_MODEL_PATH = MODELS_DIR / "trash_mbari_09072023_640imgsz_50epochs_yolov8.pt"
FATHOMNET_MODEL_URL = (
    "https://huggingface.co/FathomNet/trash-detector/resolve/main/"
    "trash_mbari_09072023_640imgsz_50epochs_yolov8.pt"
)
FATHOMNET_DEBRIS_CLASSES = {"trash"}

DEFAULT_CONF_THRESH = 0.20
MAX_IMAGE_WIDTH = 1280

CLIP_DEBRIS_THRESHOLD = 0.50
CLIP_BOX_BG_THRESHOLD = 0.65

CLIP_MATERIAL_GROUPS = {
    "Plastic": [
        "a plastic shopping bag, grocery bag, or translucent plastic film floating in water",
        "a clear, dirty, weathered, or algae-covered plastic water bottle with a screw cap",
        "a crushed PET plastic beverage bottle or soda bottle floating underwater",
        "a plastic cup, food container, jug, bucket, or snack food wrapper",
        "white styrofoam or foam cup",
        "a disposable red, colored, or plastic cigarette lighter",
    ],
    "Rubber": [
        "a black rubber car tire, vehicle tyre, rubber wheel, or sunken tire on seabed",
        "a rubber flip flop, sandal, rubber boot, or shoe sole",
        "a dark rubber hose, rubber mat, rubber gasket, or vulcanized rubber scrap",
    ],
    "Metal": [
        "a cylindrical aluminum soda can, metallic beverage can, or tin can with a metal pull-tab top or bottom",
        "a rusted steel drum, aerosol spray can, or metallic scrap sheet",
    ],
    "Glass": [
        "a rigid glass bottle or glass jar",
    ],
    "Fishing Gear": [
        "a tangled woven fishing net, mesh trap, or fishing line",
        "a thick coiled hemp rope or braided marine rope",
    ],
    "E-Waste": [
        "a black electrical power plug, AC charger adapter, or insulated power cable",
        "electronic waste, circuit board, battery, smartphone, or discarded electronics",
    ],
    "Paper / Wood / Cloth": [
        "a wet cardboard box, paper drink carton, or wooden plank",
        "discarded fabric, clothing, towel, or textile rag",
    ],
}

CLIP_BOX_BG_PROMPTS = [
    "empty dark blue ocean water or blurry underwater background with no object",
    "water ripples, bubbles, light reflection, or glare on water",
]

CLIP_WILDLIFE_PROMPTS = [
    "a sea turtle, fish, shark, whale, dolphin, seal, bird, crab, or marine animal",
    "a scuba diver, swimmer, or person",
]

CLIP_SONAR_OBJECT_PROMPTS = [
    (
        "Submerged Sonar Debris",
        "a side-scan sonar target showing submerged debris, wreckage, or an object with an acoustic shadow on the seabed",
    ),
]

CLIP_SONAR_BG_PROMPTS = [
    "empty flat sandy seabed sonar texture with no objects or wrecks",
    "vertical dark sonar nadir stripe or empty scan border",
]

CLIP_DEBRIS_PROMPTS = [
    "plastic bottles and trash floating in ocean water",
    "marine debris and plastic waste polluting the sea",
    "plastic bags, bottles, or garbage underwater or on a beach",
    "floating litter and pollution in water",
]

CLIP_CLEAN_PROMPTS = [
    "a close-up photo of a bird, parrot, or wildlife with no trash",
    "an animal, pet, or person with no garbage or litter",
    "clean ocean water, waves, or beach with no plastic or trash",
    "a vehicle, building, indoor object, or nature landscape with no trash",
]

CLIP_SCENE_GROUPS = {
    "side_scan_sonar": [
        "a side-scan sonar image of the seabed showing a sunken wreck, airplane, ship, or submerged debris",
        "amber, yellow, or grayscale underwater acoustic sonar scan with bright target highlights and dark shadows",
    ],
    "underwater_debris": [
        "underwater plastic trash and garbage submerged in the ocean or seabed",
        "marine debris floating underwater in blue sea water",
        "a sunken rubber car tire, tyre, or heavy rubber debris resting on a coral reef or seabed",
    ],
    "coastal_surface_debris": [
        "plastic bottles, bags, lighters, and litter floating on the ocean or river surface",
        "coastal pollution, floating trash, and plastic waste on water",
    ],
    "beach_dry_litter": [
        "plastic bottles, cans, wrappers, lighters, and trash scattered on dry beach sand or ground",
        "littered shoreline or sand covered in discarded plastic packaging and garbage",
    ],
    "wildlife_animal": [
        "a close-up photo of a bird, parrot, animal, or wildlife with no trash",
        "a marine animal, fish, turtle, or pet with no garbage",
    ],
    "clean_non_debris": [
        "clean ocean water, waves, or beach with no plastic or garbage",
        "a person, vehicle, building, or everyday object with no litter",
        "empty flat seabed side-scan sonar with no objects or wrecks",
    ],
}

SCENE_LABELS = {
    "side_scan_sonar": "Side-Scan Sonar Debris / Wreck",
    "underwater_debris": "Underwater Marine Debris",
    "coastal_surface_debris": "Surface / Coastal Debris",
    "beach_dry_litter": "Beach / Shoreline Litter",
    "wildlife_animal": "Wildlife / Animal (No Debris)",
    "clean_non_debris": "Clean / Non-Debris Scene",
}

WORLD_DEBRIS_CLASSES = [
    "plastic bottle",
    "water bottle",
    "plastic bag",
    "plastic cup",
    "tin can",
    "soda can",
    "glass bottle",
    "styrofoam",
    "fishing net",
    "rope",
    "food packaging",
    "cardboard box",
    "tire",
    "rubber tire",
    "car tire",
    "rubber tyre",
    "rubber hose",
    "rubber mat",
    "rubber boot",
    "rubber sandal",
    "flip flop",
    "plastic lighter",
    "cigarette lighter",
    "lighter",
    "electronic waste",
    "power plug",
    "charger",
    "electrical cable",
    "battery",
    "cell phone",
    "trash",
    "garbage",
    "litter",
]

WORLD_BG_CLASSES = [
    "bird",
    "parrot",
    "dog",
    "cat",
    "person",
    "car",
    "building",
    "tree",
    "sky",
    "sand",
    "water",
    "boat",
]

# BGR colors for OpenCV drawing
BOX_COLOR = (0, 235, 255)
GRID_COLOR = (230, 230, 230)
HOTSPOT_FILL_COLOR = (30, 30, 230)
HOTSPOT_BORDER_COLOR = (50, 50, 255)
HOTSPOT_TEXT_COLOR = (70, 70, 255)

TARGET_CLASSES = [
    # Plastics & Packaging
    "plastic bottle",
    "plastic bag",
    "clear plastic",
    "floating plastic",
    "plastic cup",
    "plastic container",
    "plastic wrapper",
    "plastic fragment",
    "plastic cap",
    "plastic straw",
    "plastic jug",
    "plastic bucket",
    "plastic crate",
    "plastic tarp",
    "plastic cutlery",
    "food packaging",
    "takeout box",
    "bubble wrap",
    "shrink wrap",
    # Foam & Polystyrene
    "styrofoam",
    "foam block",
    "foam cup",
    "polystyrene",
    # Fishing & Maritime Gear
    "fishing net",
    "fishing line",
    "rope",
    "buoy",
    "fishing float",
    "crab trap",
    "nylon mesh",
    # Metal
    "tin can",
    "aluminum can",
    "soda can",
    "aerosol can",
    "metal barrel",
    "scrap metal",
    # Glass
    "glass bottle",
    "glass jar",
    "broken glass",
    # Rubber & Footwear
    "tire",
    "rubber tire",
    "car tire",
    "rubber tyre",
    "rubber hose",
    "rubber mat",
    "rubber boot",
    "rubber sandal",
    "flip flop",
    "shoe",
    "sandal",
    "rubber glove",
    "balloon",
    # Paper, Wood, Textiles & Personal Waste
    "cardboard box",
    "drink carton",
    "paper cup",
    "wooden plank",
    "wooden pallet",
    "cloth",
    "clothing",
    "face mask",
    "cigarette butt",
    "plastic lighter",
    "cigarette lighter",
    "lighter",
    # General Catch-alls & E-Waste
    "electronic waste",
    "power plug",
    "charger",
    "electrical cable",
    "battery",
    "cell phone",
    "marine debris",
    "floating trash",
    "garbage",
    "litter",
]

WATER_BG_CLASSES = [
    "water",
    "ocean",
    "wave",
    "water ripple",
    "water surface",
    "reflection",
    "sunlight",
    "foam",
    "bubble",
    "sky",
    "sand",
    "shore",
    "coast",
    "horizon",
    "fish",
    "coral",
    "rock",
    "bird",
    "parrot",
    "macaw",
    "eagle",
    "owl",
    "duck",
    "seagull",
    "animal",
    "wildlife",
    "dog",
    "cat",
    "horse",
    "bear",
    "snake",
    "turtle",
    "whale",
    "dolphin",
    "seal",
    "feather",
    "beak",
    "wing",
    "tree",
    "plant",
    "flower",
    "grass",
    "leaf",
    "mountain",
    "car",
    "building",
    "house",
    "furniture",
    "boat",
    "person",
    "face",
    "hand",
]

SKIP_BG_WORDS = {
    "water",
    "ocean",
    "sea",
    "wave",
    "ripple",
    "reflection",
    "foam",
    "bubble",
    "sky",
    "cloud",
    "sun",
    "sunlight",
    "glare",
    "sand",
    "shore",
    "coast",
    "horizon",
    "seafloor",
    "seabed",
    "surface",
    "lake",
    "river",
    "pond",
    "background",
    "shadow",
    "light",
    "surf",
    "splash",
    "spray",
    "underwater",
    "summer",
    "evening",
}
