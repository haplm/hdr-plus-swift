return {
    LrSdkVersion = 6.0,
    LrSdkMinimumVersion = 6.0,

    LrToolkitIdentifier = 'local.burstphoto.mod.v3',
    LrPluginName = 'Burst Photo Mod v3',
    LrPluginInfoUrl = 'https://burst.photo/',

    LrLibraryMenuItems = {
        {
            title = 'Burst Photo Mod v3 — Process Selected Burst…',
            file = 'ProcessBurstDialog.lua',
        },
        {
            title = 'Burst Photo Mod v3 — Auto-Group & Process All Selected…',
            file = 'AutoGroupSelected.lua',
        },
        {
            title = 'Burst Photo Mod v3 — Quick: Night Handheld',
            file = 'QuickNight.lua',
        },
        {
            title = 'Burst Photo Mod v3 — Quick: Indigo Night (HDR)',
            file = 'QuickIndigo.lua',
        },
        {
            title = 'Burst Photo Mod v3 — Quick: Super-Res 2x (+IBP)',
            file = 'QuickSR2x.lua',
        },
    },

    LrExportMenuItems = {
        {
            title = 'Burst Photo Mod v3 — Process Selected Burst…',
            file = 'ProcessBurstDialog.lua',
        },
        {
            title = 'Burst Photo Mod v3 — Auto-Group & Process All Selected…',
            file = 'AutoGroupSelected.lua',
        },
    },

    VERSION = { major = 3, minor = 0, revision = 0, build = 300 },
}
