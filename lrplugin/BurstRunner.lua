local LrApplication = import 'LrApplication'
local LrDialogs = import 'LrDialogs'
local LrFileUtils = import 'LrFileUtils'
local LrPathUtils = import 'LrPathUtils'
local LrPrefs = import 'LrPrefs'
local LrProgressScope = import 'LrProgressScope'
local LrTasks = import 'LrTasks'

local BurstRunner = {}

BurstRunner.PRESETS = {
    { title = 'Night Handheld (8-DOF + BM3D + RL)',        value = 'night'  },
    { title = 'Indigo Night HDR (+ Local Laplacian)',      value = 'indigo' },
    { title = 'Deblur 1/15s (Fourier Burst Accumulation)', value = 'deblur' },
    { title = 'True-Color 1x (Demosaic-Free RGB + IBP)',   value = 'sr1x'   },
    { title = 'Super-Res 1.5x (+ IBP)',                    value = 'sr1.5x' },
    { title = 'Super-Res 2x (4x MP + IBP)',                value = 'sr2x'   },
    { title = 'Virtual ND (Handheld Long Exposure)',       value = 'nd'     },
    { title = 'Remove Crowds (Temporal Median)',           value = 'crowds' },
}

local function shellQuote(str)
    return "'" .. tostring(str):gsub("'", "'\\''") .. "'"
end

local function findCliBinary()
    local bundled = LrPathUtils.child(LrPathUtils.child(_PLUGIN.path, 'bin'), 'burstphoto-cli')
    if LrFileUtils.exists(bundled) == 'file' then
        return bundled
    end
    local candidates = {
        '/opt/homebrew/bin/burstphoto-cli',
        '/usr/local/bin/burstphoto-cli',
    }
    for _, path in ipairs(candidates) do
        if LrFileUtils.exists(path) == 'file' then
            return path
        end
    end
    return nil
end

local function readTail(path, maxLines)
    local f = io.open(path, 'r')
    if not f then return '(no log output)' end
    local lines = {}
    for line in f:lines() do
        table.insert(lines, line)
    end
    f:close()
    local startIdx = math.max(1, #lines - (maxLines or 14) + 1)
    local out = {}
    for i = startIdx, #lines do
        table.insert(out, lines[i])
    end
    return table.concat(out, '\n')
end

local function parseSavedPathsAndRefs(logPath)
    local f = io.open(logPath, 'r')
    if not f then return {}, {} end
    local saved = {}
    local refs = {}
    for line in f:lines() do
        local p = line:match('^Saved:%s+(.-)%s+%(')
        if p and #p > 0 then
            table.insert(saved, p)
        end
        local refName = line:match('ref=([^,]+)')
        if refName and #refName > 0 then
            table.insert(refs, refName)
        end
    end
    f:close()
    return saved, refs
end

function BurstRunner.getPrefs()
    local prefs = LrPrefs.prefsForPlugin()
    if prefs.preset == nil then prefs.preset = 'night' end
    if prefs.nr == nil then prefs.nr = 13 end
    if prefs.autoGroup == nil then prefs.autoGroup = false end
    if prefs.gapSeconds == nil then prefs.gapSeconds = 2.5 end
    if prefs.saveInSource == nil then prefs.saveInSource = true end
    if prefs.importToCatalog == nil then prefs.importToCatalog = true end
    if prefs.stackWithOriginals == nil then prefs.stackWithOriginals = true end
    if prefs.skipExisting == nil then prefs.skipExisting = false end
    return prefs
end

function BurstRunner.run(opts)
    LrTasks.startAsyncTask(function()
        local cli = findCliBinary()
        if not cli then
            LrDialogs.message(
                'Burst Photo Mod v3',
                'Could not locate burstphoto-cli inside the plugin bundle (bin/burstphoto-cli). Rebuild the plugin via scripts/build.sh.',
                'critical'
            )
            return
        end

        local catalog = LrApplication.activeCatalog()
        local photos = catalog:getTargetPhotos()
        if not photos or #photos < 2 then
            LrDialogs.message(
                'Burst Photo Mod v3',
                'Please select at least 2 RAW/DNG photos in the Library grid before running Burst Photo Mod.',
                'info'
            )
            return
        end

        local paths = {}
        local photoByFilename = {}
        local missingCount = 0
        for _, photo in ipairs(photos) do
            local p = photo:getRawMetadata('path')
            if p and LrFileUtils.exists(p) == 'file' then
                table.insert(paths, p)
                photoByFilename[LrPathUtils.leafName(p)] = photo
            else
                missingCount = missingCount + 1
            end
        end

        if #paths < 2 then
            LrDialogs.message(
                'Burst Photo Mod v3',
                'Fewer than 2 selected photos are available on disk (missing or offline: ' .. tostring(missingCount) .. ').',
                'warning'
            )
            return
        end

        local preset = opts.preset or 'night'
        local nr = tonumber(opts.nr) or 13
        local autoGroup = opts.autoGroup == true
        local gapSeconds = tonumber(opts.gapSeconds) or 2.5
        local saveInSource = (opts.saveInSource ~= false)
        local importToCatalog = (opts.importToCatalog ~= false)
        local stackWithOriginals = (opts.stackWithOriginals ~= false)
        local skipExisting = (opts.skipExisting == true)

        local title = string.format('Burst Photo Mod v3 (%s — %d photos)', preset, #paths)
        local progress = LrProgressScope({ title = title })
        progress:setIndeterminate()

        local args = {
            shellQuote(cli),
            '--preset', shellQuote(preset),
            '--nr', tostring(math.floor(nr)),
        }

        if autoGroup then
            table.insert(args, '--auto-group')
            table.insert(args, '--gap')
            table.insert(args, string.format('%.1f', gapSeconds))
        end

        if saveInSource then
            table.insert(args, '--save-in-source')
        else
            local outDir = LrPathUtils.child(LrPathUtils.getStandardFilePath('pictures'), 'Burst Photo')
            LrFileUtils.createAllDirectories(outDir)
            table.insert(args, '--out')
            table.insert(args, shellQuote(outDir))
        end

        if skipExisting then
            table.insert(args, '--skip-existing')
        end

        for _, p in ipairs(paths) do
            table.insert(args, shellQuote(p))
        end

        local logPath = '/tmp/burstphoto_lr_last.log'
        local cmd = table.concat(args, ' ') .. ' > ' .. shellQuote(logPath) .. ' 2>&1'
        local exitCode = LrTasks.execute(cmd)

        if exitCode ~= 0 then
            progress:done()
            LrDialogs.message(
                'Burst Photo Mod v3 — Processing Failed',
                'burstphoto-cli exited with code ' .. tostring(exitCode) .. '.\n\nLog:\n' .. readTail(logPath, 14),
                'critical'
            )
            return
        end

        local savedPaths, refNames = parseSavedPathsAndRefs(logPath)
        if #savedPaths == 0 then
            progress:done()
            LrDialogs.message(
                'Burst Photo Mod v3',
                'No new merged DNGs were written (all bursts may already exist or no bursts matched the EXIF time gap).\n\nLog:\n' .. readTail(logPath, 10),
                'info'
            )
            return
        end

        local importedPhotos = {}
        if importToCatalog then
            progress:setCaption('Importing ' .. tostring(#savedPaths) .. ' merged DNG(s) into Lightroom Catalog…')
            catalog:withWriteAccessDo('Import Burst Photo Mod DNG', function()
                local kw = catalog:createKeyword('BurstPhotoMod', {}, true, nil, true)
                for idx, outPath in ipairs(savedPaths) do
                    if LrFileUtils.exists(outPath) == 'file' then
                        local existing = catalog:findPhotoByPath(outPath)
                        local newPhoto = existing
                        if not newPhoto then
                            local anchor = nil
                            if stackWithOriginals then
                                local refName = refNames[idx]
                                anchor = (refName and photoByFilename[refName]) or photos[1]
                            end
                            if anchor then
                                newPhoto = catalog:addPhoto(outPath, anchor, 'above')
                            else
                                newPhoto = catalog:addPhoto(outPath)
                            end
                        end
                        if newPhoto then
                            if kw then newPhoto:addKeyword(kw) end
                            table.insert(importedPhotos, newPhoto)
                        end
                    end
                end
            end)

            if #importedPhotos > 0 then
                catalog:setSelectedPhotos(importedPhotos[1], importedPhotos)
            end
        end

        progress:done()

        local summaryMsg = string.format(
            'Created %d merged DNG file(s) using preset "%s".\n%s',
            #savedPaths,
            preset,
            importToCatalog and 'Imported & selected in your Lightroom Catalog.' or ('Saved to: ' .. LrPathUtils.parent(savedPaths[1]))
        )
        LrDialogs.showBezel(summaryMsg, 4)
    end)
end

return BurstRunner
