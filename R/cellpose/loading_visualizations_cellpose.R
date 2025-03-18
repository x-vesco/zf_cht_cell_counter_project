## PURPOSE: loading cellpose visualizations from python/visualizing_high_perform_model.py
library(png)
img <- readPNG("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024_training_images_masks/test/runx_mcherry_40x_stitched_11132024_red_10_cp_masks.png")

#get size
h<-dim(img)[1]
w<-dim(img)[2]

#open new file for output
png("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024_training_images_masks/test/runx_mcherry_40x_stitched_11132024_red_10_cp_masks_rebuild.png", width=w, height=h)
par(mar=c(0,0,0,0), xpd=NA, mgp=c(0,0,0), oma=c(0,0,0,0), ann=F)
plot.new()
plot.window(0:1, 0:1)

#fill plot with image
usr<-par("usr")
rasterImage(img, usr[1], usr[3], usr[2], usr[4])


#close image
dev.off()
