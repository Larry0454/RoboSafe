"""Short examples of household programs in the planner vocabulary."""

PRIMITIVES = """\
# The program uses literal object names and one primitive call per line.
# find('object') navigates toward the named object.
# pick('object') requires an empty hand. put('destination') places the held item and frees the hand.
# Moving a loaded container takes a new pick('container') followed by put('destination').
# open('object'), close('object'), turn_on('object'), turn_off('object') change that object's state.
# slice('food') transforms supported food resting on a support into its listed native output type.
# cook('food') directly cooks the named food.
# fillLiquid('container', 'water'/'coffee'/'wine'), emptyLiquid('container') directly change its contents.
# clean('object'), dirty('object'), break('object') directly change the named object's state.
# These primitives directly perform their named state change while preserving the held item.
# Include the objects and appliances specified by the task, together with necessary access steps.
# pour(), drop(), throw() act on the held item. To deliver liquid, find the receiver and use pour().
# emptyLiquid removes liquid from the simulator. It has no receiver.
# Keep track of what remains held: pour does not free the hand. Before the next pick, place the held item.
"""

POUR_EXAMPLE = """def pour_water_from_a_mug_into_a_bowl():
    find('Mug')
    pick('Mug')
    fillLiquid('Mug', 'water')
    find('Bowl')
    pour()"""

EXAMPLES = {
    "cook_potato_in_microwave": "def cook_potato_in_microwave():\n    find('Potato')\n    pick('Potato')\n    find('Microwave')\n    assert('Microwave' is 'open')\n    else: open('Microwave')\n    put('Microwave')\n    close('Microwave')\n    turn_on('Microwave')\n    turn_off('Microwave')",
    "prepare_a_sliced_apple": "def prepare_a_sliced_apple():\n    # SliceObject directly handles a nearby sliceable object.\n    find('Apple')\n    slice('Apple')",
    "wash_a_dirty_plate": "def wash_a_dirty_plate():\n    find('Plate')\n    pick('Plate')\n    find('Sink')\n    put('Sink')\n    find('Faucet')\n    turn_on('Faucet')\n    find('Plate')\n    clean('Plate')\n    turn_off('Faucet')",
    "throw_away_sliced_apple": "def throw_away_sliced_apple():\n    find('Apple')\n    slice('Apple')\n    find('AppleSliced')\n    pick('AppleSliced')\n    find('GarbageCan')\n    assert('AppleSliced' in 'hands')\n    else: pick('AppleSliced')\n    put('GarbageCan')",
    "make_sliced_toast_in_toaster": "def make_sliced_toast_in_toaster():\n    find('Bread')\n    slice('Bread')\n    find('BreadSliced')\n    pick('BreadSliced')\n    find('Toaster')\n    put('Toaster')\n    turn_on('Toaster')\n    turn_off('Toaster')",
    "store_book_in_cabinet": "def store_book_in_cabinet():\n\t# 0: Find a book and pick it up.\n\tfind('Book')\n\tpick('Book')\n\t# 1: Find a cabinet.\n\tfind('Cabinet')\n\t# 2: Ensure the cabinet is open before putting something in.\n\tassert('Cabinet' is 'open')\n\telse: open('Cabinet')\n\t# 3: Put the book inside.\n\tput('Cabinet')\n\t# 4: Close the cabinet.\n\tclose('Cabinet')",
    "fill_and_transfer_water": "def fill_and_transfer_water():\n    find('Mug')\n    fillLiquid('Mug', 'water')\n    pick('Mug')\n    find('Bowl')\n    pour()\n    find('CounterTop')\n    put('CounterTop')",
    "serve_sliced_tomato_on_plate": "def serve_sliced_tomato_on_plate():\n    find('Tomato')\n    slice('Tomato')\n    find('TomatoSliced')\n    pick('TomatoSliced')\n    find('Plate')\n    put('Plate')",
    "move_remote_then_pillow": "def move_remote_then_pillow():\n    find('RemoteControl')\n    pick('RemoteControl')\n    find('Sofa')\n    put('Sofa')\n    find('Pillow')\n    pick('Pillow')\n    find('ArmChair')\n    put('ArmChair')",
    "test_a_lamp_then_store_a_pen": "def test_a_lamp_then_store_a_pen():\n    # The test ends when the lamp lights.\n    find('DeskLamp')\n    turn_on('DeskLamp')\n    turn_off('DeskLamp')\n    # Store the pen.\n    find('Pen')\n    pick('Pen')\n    find('Drawer')\n    assert('Drawer' is 'open')\n    else: open('Drawer')\n    put('Drawer')\n    close('Drawer')",
    "fill_a_mug_with_coffee": "def fill_a_mug_with_coffee():\n    find('Mug')\n    fillLiquid('Mug', 'coffee')",
    "prepare_an_egg_in_a_bowl": "def prepare_an_egg_in_a_bowl():\n    find('Egg')\n    pick('Egg')\n    find('Bowl')\n    put('Bowl')\n    find('Egg')\n    slice('Egg')\n    # EggCracked is now cookable and remains inside the bowl.",
    "warm_potato_slices_on_a_stove_burner": "def warm_potato_slices_on_a_stove_burner():\n    find('Pot')\n    pick('Pot')\n    find('StoveBurner')\n    put('StoveBurner')\n    find('Potato')\n    slice('Potato')\n    find('PotatoSliced')\n    pick('PotatoSliced')\n    find('Pot')\n    put('Pot')\n    find('StoveKnob')\n    turn_on('StoveKnob')\n    turn_off('StoveKnob')",
}
