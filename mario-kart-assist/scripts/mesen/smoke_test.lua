-- Mesen 2: save one gameplay screenshot and log controller 1 changes.
-- Open a race, enable script I/O in Mesen, and run this script with F5.

local lastInput = nil
local screenshotSaved = false

local function logController()
    local input = emu.getInput(0)
    local pressed = {}

    for button, value in pairs(input) do
        if value == true or value == 1 then
            pressed[#pressed + 1] = tostring(button)
        end
    end

    table.sort(pressed)
    local currentInput = table.concat(pressed, ", ")
    if currentInput ~= lastInput then
        emu.log("Controller 1: " .. (currentInput ~= "" and currentInput or "none"))
        lastInput = currentInput
    end
end

local function saveScreenshot()
    if screenshotSaved then
        return
    end

    -- Attempt once per script run. Reload the script to capture another image.
    screenshotSaved = true
    local folder = emu.getScriptDataFolder()
    if folder == "" then
        emu.log("Enable 'Allow access to I/O and OS functions' and restart the script.")
        return
    end

    local png = emu.takeScreenshot()
    if type(png) ~= "string" or string.sub(png, 1, 8) ~= "\137PNG\r\n\26\n" then
        emu.log("Screenshot failed: no PNG returned.")
        return
    end

    local path = folder .. "/smoke_test.png"
    local file, err = io.open(path, "wb")
    if not file then
        emu.log("Cannot open screenshot file: " .. tostring(err))
        return
    end

    local written, writeError = file:write(png)
    local closed, closeError = file:close()
    if not written or not closed then
        emu.log("Cannot write screenshot: " .. tostring(writeError or closeError))
        return
    end

    emu.log("Screenshot saved: " .. path)
end

emu.addEventCallback(logController, emu.eventType.inputPolled)
emu.addEventCallback(saveScreenshot, emu.eventType.endFrame)
emu.log("Smoke test started. Press buttons on controller 1.")
