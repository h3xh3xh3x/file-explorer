A read-only file system explorer for Model Context Protocol. 

## Installation
Add file-explorer.py to your MCP client's config.json  
For Claude desktop, the correct config file is %appdata%\\Claude\\claude_desktop_config.json  
For LM studio, %userprofile%\\.cache\\lm-studio\\mcp.json  
For Google Antigravity, %userprofile%\\.gemini\\antigravity\\mcp_config.json  
```
{
	"mcpServers": {
		"file-explorer": {
			"command": "uv",
			"args": [
				"--directory",
				"C:\\Users\\Lennart\\Desktop\\code\\mcp\\file-explorer",
				"run",
				"file-explorer.py"
			]
		}
	}
}
```
I plan to keep this version read-only and make a fork with write access.  
  
## Tools  
load_image - Allows vision models to view images with low token cost  
load_thumbnail - Smaller version  

info - Returns server configuration and capabilities.  
ls  
stat  
cat  
head  
tail  
read_range  
cat_tail  
grep  
find  
tree  
