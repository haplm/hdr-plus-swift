local LrBinding = import 'LrBinding'
local LrDialogs = import 'LrDialogs'
local LrFunctionContext = import 'LrFunctionContext'
local LrView = import 'LrView'

local BurstRunner = require 'BurstRunner'

LrFunctionContext.callWithContext('BurstPhotoModAutoGroup', function(context)
    local prefs = BurstRunner.getPrefs()
    local props = LrBinding.makePropertyTable(context)
    props.preset = prefs.preset
    props.nr = prefs.nr
    props.gapSeconds = prefs.gapSeconds
    props.saveInSource = prefs.saveInSource
    props.importToCatalog = prefs.importToCatalog
    props.stackWithOriginals = prefs.stackWithOriginals
    props.skipExisting = true

    local f = LrView.osFactory()
    local bind = LrView.bind

    local contents = f:column {
        bind_to_object = props,
        spacing = f:control_spacing(),
        fill_horizontal = 1,

        f:static_text {
            title = 'Automatically finds all multi-frame bursts in your selection (e.g. an entire shoot or folder) using EXIF timestamps, skips single shots, and merges every burst on the GPU.',
            width_in_chars = 56,
            height_in_lines = 3,
        },

        f:row {
            spacing = f:label_spacing(),
            f:static_text { title = 'Workflow Preset:', width = 140, alignment = 'right' },
            f:popup_menu {
                value = bind 'preset',
                items = BurstRunner.PRESETS,
                width = 300,
            },
        },

        f:row {
            spacing = f:label_spacing(),
            f:static_text { title = 'Max EXIF gap (sec):', width = 140, alignment = 'right' },
            f:edit_field {
                value = bind 'gapSeconds',
                min = 0.5,
                max = 30.0,
                precision = 1,
                width_in_digits = 5,
            },
        },

        f:checkbox {
            title = 'Save merged DNGs next to source RAWs',
            value = bind 'saveInSource',
        },
        f:checkbox {
            title = 'Import merged DNGs back into Catalog & stack with originals',
            value = bind 'importToCatalog',
        },
        f:checkbox {
            title = 'Skip bursts that already have a merged DNG',
            value = bind 'skipExisting',
        },
    }

    local result = LrDialogs.presentModalDialog {
        title = 'Burst Photo Mod v3 — Auto-Group Batch Processor',
        contents = contents,
        actionVerb = 'Find & Process Bursts',
    }

    if result == 'ok' then
        prefs.preset = props.preset
        prefs.gapSeconds = props.gapSeconds
        prefs.saveInSource = props.saveInSource
        prefs.importToCatalog = props.importToCatalog
        prefs.skipExisting = props.skipExisting

        BurstRunner.run({
            preset = props.preset,
            nr = props.nr,
            autoGroup = true,
            gapSeconds = props.gapSeconds,
            saveInSource = props.saveInSource,
            importToCatalog = props.importToCatalog,
            stackWithOriginals = props.importToCatalog,
            skipExisting = props.skipExisting,
        })
    end
end)
