"""Twenty complementary property pairs; no revision, conflict or ownership change."""

# canonical object, alternative label, (property, value, clause) at opening and closing
OBJECTS = [
    ('visitor demonstration handset', 'guest controller',
     ('housing_colour', 'dark green', 'has a dark green shell'),
     ('charging_port', 'USB-C', 'uses a USB-C charging port')),
    ('archive playback unit', 'replay deck',
     ('housing_material', 'aluminium', 'has an aluminium enclosure'),
     ('power_source', 'rechargeable cell', 'is powered by a rechargeable cell')),
    ('museum audio guide', 'gallery companion',
     ('body_shape', 'oval', 'has an oval housing'),
     ('audio_connection', 'headphone jack', 'has a headphone jack')),
    ('outreach display stand', 'roadshow pedestal',
     ('frame_material', 'walnut', 'has a walnut frame'),
     ('base_surface', 'non-slip', 'has a non-slip base')),
    ('field recording module', 'location recorder',
     ('case_finish', 'matte black', 'has a matte black finish'),
     ('storage', 'removable memory card', 'stores recordings on a removable memory card')),
    ('training feedback pad', 'practice console',
     ('cover_material', 'silicone', 'has a silicone cover'),
     ('input_type', 'tactile keys', 'uses tactile keys')),
    ('partner demonstration speaker', 'showcase sound pod',
     ('body_shape', 'cylindrical', 'has a cylindrical case'),
     ('wireless_connection', 'Bluetooth', 'supports a Bluetooth connection')),
    ('visitor registration tablet', 'welcome slate',
     ('frame_colour', 'white', 'has a white frame'),
     ('authentication_sensor', 'fingerprint reader', 'includes a fingerprint reader')),
    ('accessibility test keypad', 'inclusive input board',
     ('keycap_colour', 'orange', 'has orange keycaps'),
     ('accessibility_feature', 'raised Braille markers', 'has raised Braille markers')),
    ('library checkout scanner', 'circulation wand',
     ('grip_shape', 'narrow', 'has a narrow handgrip'),
     ('network_port', 'Ethernet', 'has an Ethernet port')),
    ('classroom listening hub', 'lesson audio station',
     ('status_light_colour', 'blue', 'has a blue status light'),
     ('headphone_socket_count', 'two', 'has two headphone sockets')),
    ('exhibition control puck', 'showfloor selector',
     ('body_shape', 'circular', 'has a circular body'),
     ('mounting', 'magnetic', 'uses a magnetic mount')),
    ('workshop timing device', 'session clock',
     ('display_colour', 'amber', 'has an amber display'),
     ('alert_type', 'vibration', 'provides a vibration alert')),
    ('reception check-in terminal', 'arrival kiosk',
     ('case_material', 'steel', 'has a steel case'),
     ('input_sensor', 'barcode reader', 'includes a barcode reader')),
    ('mobile demonstration kit', 'travelling demo pack',
     ('case_padding', 'padded', 'has a padded case'),
     ('charging_source', 'solar panel', 'can charge through a solar panel')),
    ('calibration reference box', 'benchmark enclosure',
     ('lid_transparency', 'transparent', 'has a transparent lid'),
     ('environment_sensor', 'humidity', 'contains a humidity sensor')),
    ('inspection camera module', 'optics check unit',
     ('weather_protection', 'weather-sealed', 'has a weather-sealed body'),
     ('lens_mount', 'replaceable lens', 'accepts a replaceable lens')),
    ('translation listening unit', 'language monitor',
     ('cover_colour', 'soft grey', 'has a soft grey cover'),
     ('volume_control', 'tactile wheel', 'has a tactile volume wheel')),
    ('stocktaking reader', 'inventory probe',
     ('grip_material', 'cork', 'has a cork grip'),
     ('wireless_sensor', 'NFC antenna', 'contains an NFC antenna')),
    ('loan return station', 'check-back dock',
     ('frame_construction', 'folded metal', 'has a folded metal frame'),
     ('measurement_sensor', 'weight', 'includes a weight sensor')),
]


def definitions(aliases=False):
    result = []
    for i, (canonical, alias, first, second) in enumerate(OBJECTS):
        # Counterbalance which surface names the first/second attribute in alias cases.
        first_name = alias if aliases and i % 2 else canonical
        second_name = canonical if aliases and i % 2 else alias if aliases else canonical
        cue = ''
        if aliases:
            cue = [
                f"The equipment label says '{canonical}'; the booking sheet lists that unit as '{alias}'. ",
                f"For the {canonical}, the storage label uses '{alias}'. ",
                f"The {canonical} is filed under '{alias}' in the loan log. ",
                f"The {canonical} arrived with a label reading '{alias}'. ",
            ][i % 4]
        opening = f'Marketing: {cue}The {first_name} {first[2]}.'
        closing = f'Project Manager: The {second_name} {second[2]}.'
        result.append(dict(
            kind='alias_attributes' if aliases else 'same_name_attributes',
            scope=canonical, opening=opening, closing=closing,
            expected=f'The {canonical} {first[2]} and {second[2]}. Both properties describe one object.',
            incorrect='One property is omitted, either property is changed, or the properties are attributed to different objects.',
            anchors=[canonical, alias],
            entity=dict(canonical=canonical, aliases=[alias] if aliases else []),
            facts=[dict(slot=first[0], value=first[1], clause=first[2], turn='opening', surface=first_name),
                   dict(slot=second[0], value=second[1], clause=second[2], turn='closing', surface=second_name)],
            alias_cue=cue.strip()))
    return result
