local LrBinding = import 'LrBinding'
local LrDialogs = import 'LrDialogs'
local LrFunctionContext = import 'LrFunctionContext'
local LrView = import 'LrView'

local BurstRunner = require 'BurstRunner'

LrFunctionContext.callWithContext('BurstPhotoModDialog', function(context)
    local prefs = BurstRunner.getPrefs()
    local props = LrBinding.makePropertyTable(context)
    props.preset = prefs.preset
    props.nr = prefs.nr
    props.autoGroup = false
    props.gapSeconds = prefs.gapSeconds
    props.saveInSource = prefs.saveInSource
    props.importToCatalog = prefs.importToCatalog
    props.stackWithOriginals = prefs.stackWithOriginals
    props.skipExisting = prefs.skipExisting

    local f = LrView.osFactory()
    local bind = LrView.bind

    local contents = f:column {
        bind_to_object = props,
        spacing = f:control_spacing(),
        fill_horizontal = 1,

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
            f:static_text { title = 'Noise Reduction (1–23):', width = 140, alignment = 'right' },
            f:slider {
                value = bind 'nr',
                min = 1,
                max = 23,
                integral = true,
                width = 230,
            },
            f:static_text {
                title = bind 'nr',
                width = 40,
            },
        },

        f:separator { fill_horizontal = 1 },

        f:checkbox {
            title = 'Auto-group selected photos into multiple bursts by EXIF timestamp',
            value = bind 'autoGroup',
        },

        f:row {
            spacing = f:label_spacing(),
            f:static_text { title = 'Max EXIF gap (sec):', width = 140, alignment = 'right' },
            f:edit_field {
                value = bind 'gapSeconds',
                enabled = bind 'autoGroup',
                min = 0.5,
                max = 30.0,
                precision = 1,
                width_in_digits = 5,
            },
        },

        f:separator { fill_horizontal = 1 },

        f:checkbox {
            title = 'Save merged DNG directly next to source RAWs',
            value = bind 'saveInSource',
        },
        f:checkbox {
            title = 'Import merged DNG back into Lightroom Catalog',
            value = bind 'importToCatalog',
        },
        f:checkbox {
            title = 'Stack merged DNG on top of original burst',
            value = bind 'stackWithOriginals',
            enabled = bind 'importToCatalog',
        },
        f:checkbox {
            title = 'Skip bursts that already have a merged DNG',
            value = bind 'skipExisting',
        },
    }

    local result = LrDialogs.presentModalDialog {
        title = 'Burst Photo Mod v3 — Metal GPU Burst Stacker',
        contents = contents,
        actionVerb = 'Process Burst',
    }

    if result == 'ok' then
        prefs.preset = props.preset
        prefs.nr = props.nr
        prefs.gapSeconds = props.gapSeconds
        prefs.saveInSource = props.saveInSource
        prefs.importToCatalog = props.importToCatalog
        prefs.stackWithOriginals = props.stackWithOriginals
        prefs.skipExisting = props.skipExisting

        BurstRunner.run({
            preset = props.preset,
            nr = props.nr,
            autoGroup = props.autoGroup,
            gapSeconds = props.gapSeconds,
            saveInSource = props.saveInSource,
            importToCatalog = props.importToCatalog,
            stackWithOriginals = props.stackWithOriginals,
            skipExisting = props.skipExisting,
        })
    end
end)
