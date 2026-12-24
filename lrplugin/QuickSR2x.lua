local BurstRunner = require 'BurstRunner'
local prefs = BurstRunner.getPrefs()

BurstRunner.run({
    preset = 'sr2x',
    nr = prefs.nr or 13,
    autoGroup = false,
    saveInSource = prefs.saveInSource,
    importToCatalog = prefs.importToCatalog,
    stackWithOriginals = prefs.stackWithOriginals,
    skipExisting = false,
})
